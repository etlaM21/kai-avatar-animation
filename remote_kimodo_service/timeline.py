"""The seamless queue's timeline: one world-space buffer of frames, generated segment by
segment, each continuing the last (docs/seamless-motion-queue.md). Windows only.

Frames carry absolute indices from the start of the session. Every segment holds its raw
Kimodo frames (metres, Kimodo's frame: the next segment's history window is cut from
them) and the same frames retargeted onto Manny (what the player sends). The two always
have the same frame count.

    playhead   the player's position in frames (fractional: it plays at 60 Hz between
               30 fps frames). Frames below it are history; floor(playhead) and the one
               after it are being sent right now.
    tail       one past the last frame. tail - playhead is what is scheduled but unplayed.

Thread safety: one lock. The player reads two frames per tick under it (microseconds);
the scheduler splices under it. Nothing slow ever runs with the lock held - generation
and retargeting happen before a segment is handed in.
"""

from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation as R

from procedural_animation.retarget import RetargetedMotion

from .kimodo_contract import KimodoClip, MotionWindow

_ids = itertools.count(1)

_SOURCE_KEYS = ("global_rot_mats", "root_positions", "posed_joints", "foot_contacts", "smooth_root_pos")


def slice_clip(clip: KimodoClip, a: int, b: int) -> KimodoClip:
    return KimodoClip(fps=clip.fps, bone_order_names=clip.bone_order_names, meta=dict(clip.meta),
                      **{k: (None if getattr(clip, k) is None else getattr(clip, k)[a:b]) for k in _SOURCE_KEYS})


def slice_motion(m: RetargetedMotion, a: int, b: int) -> RetargetedMotion:
    return RetargetedMotion(fps=m.fps, local_quats=m.local_quats[a:b], pelvis_pos=m.pelvis_pos[a:b],
                            head_rotation=m.head_rotation[a:b],
                            manny_global={k: v[a:b] for k, v in m.manny_global.items()})


@dataclass
class Segment:
    source: KimodoClip            # raw Kimodo frames, world coordinates, metres
    motion: RetargetedMotion      # the same frames on Manny
    label: str
    meta: dict = field(default_factory=dict)
    start: int = 0                # absolute index of its first frame; set by the buffer
    uid: int = field(default_factory=lambda: next(_ids))

    def __post_init__(self) -> None:
        if self.source.num_frames != self.motion.num_frames:
            raise ValueError(f"source has {self.source.num_frames} frames, motion {self.motion.num_frames}")

    @property
    def num_frames(self) -> int:
        return self.motion.num_frames

    @property
    def end(self) -> int:
        return self.start + self.num_frames


class TimelineBuffer:
    def __init__(self, fps: float = 30.0, keep_history_s: float = 20.0) -> None:
        self.fps = fps
        self.keep_history_frames = keep_history_s * fps        # float: inf keeps everything
        self.lock = threading.RLock()
        self.segments: list[Segment] = []
        self.base = 0                 # absolute index of segments[0].start (after trimming)
        self.playhead = 0.0           # written by the player only
        # Moves on with every truncation: a generation conditioned on frames that were
        # since cut away (or that the player has since passed) must not be spliced.
        self.version = 0

    # ---- reading --------------------------------------------------------------------
    @property
    def tail(self) -> int:
        with self.lock:
            return self.segments[-1].end if self.segments else self.base

    @property
    def empty(self) -> bool:
        return not self.segments

    def unplayed_frames(self) -> float:
        with self.lock:
            return max(0.0, self.tail - 1 - self.playhead) if self.segments else 0.0

    def segment_at(self, frame: int) -> Segment | None:
        with self.lock:
            for s in self.segments:
                if s.start <= frame < s.end:
                    return s
            return None

    def source_frames(self, a: int, b: int) -> KimodoClip:
        """Raw frames a..b-1 across segment boundaries."""
        with self.lock:
            parts = []
            for s in self.segments:
                lo, hi = max(a, s.start), min(b, s.end)
                if lo < hi:
                    parts.append(slice_clip(s.source, lo - s.start, hi - s.start))
            if not parts or sum(p.num_frames for p in parts) != b - a:
                raise IndexError(f"frames {a}..{b - 1} are not all in the buffer ({self.base}..{self.tail - 1})")
            if len(parts) == 1:
                return parts[0]
            cat = {}
            for k in _SOURCE_KEYS:
                vals = [getattr(p, k) for p in parts]
                if k == "foot_contacts" and len({v.shape[1] for v in vals}) > 1:
                    # 4 columns from BVH-derived clips, 6 from Kimodo: pad with "no contact".
                    w = max(v.shape[1] for v in vals)
                    vals = [np.pad(np.asarray(v, np.float32), ((0, 0), (0, w - v.shape[1]))) for v in vals]
                cat[k] = None if any(v is None for v in vals) else np.concatenate(vals)
            return KimodoClip(fps=parts[0].fps, bone_order_names=parts[0].bone_order_names, meta={}, **cat)

    def history_window(self, end: int, n: int) -> MotionWindow | None:
        """The n frames before `end` as a request's history; None at the very start."""
        with self.lock:
            if end <= self.base or not self.segments:
                return None
            n = min(n, end - self.base)
            return MotionWindow.from_clip(self.source_frames(end - n, end), 0, n)

    def frame(self, k: int) -> tuple[np.ndarray, np.ndarray, R]:
        """Frame k on Manny: (60, 4) local quats, pelvis (3,) cm, head rotation."""
        s = self.segment_at(k)
        if s is None:
            raise IndexError(f"frame {k} not in the buffer")
        i = k - s.start
        return s.motion.local_quats[i], s.motion.pelvis_pos[i], s.motion.head_rotation[i]

    def sample(self, pos: float) -> tuple[np.ndarray, np.ndarray, R] | None:
        """Manny's pose at a fractional frame position, slerped between frame floor(pos)
        and the next one - across a segment boundary too: that is where a seam would show.
        Clamped to the last frame. None while the buffer is empty."""
        with self.lock:
            if not self.segments:
                return None
            last = self.tail - 1
            pos = min(max(pos, float(self.base)), float(last))
            k = int(np.floor(pos))
            a = pos - k
            qi, pi, hi = self.frame(k)
            if a <= 0.0 or k >= last:
                return qi, pi, hi
            qj, pj, hj = self.frame(k + 1)
        ri, rj = R.from_quat(qi), R.from_quat(qj)
        rot = ri * R.from_rotvec((ri.inv() * rj).as_rotvec() * a)
        head = hi * R.from_rotvec((hi.inv() * hj).as_rotvec() * a)
        return rot.as_quat(), pi * (1.0 - a) + pj * a, head

    # ---- writing --------------------------------------------------------------------
    def append(self, seg: Segment) -> Segment:
        with self.lock:
            seg.start = self.tail
            self.segments.append(seg)
            return seg

    def truncate_after(self, cut: int) -> int:
        """Drop every frame >= cut. Returns how many frames were dropped."""
        with self.lock:
            dropped = 0
            keep: list[Segment] = []
            for s in self.segments:
                if s.end <= cut:
                    keep.append(s)
                elif s.start < cut:
                    n = cut - s.start
                    dropped += s.num_frames - n
                    keep.append(Segment(source=slice_clip(s.source, 0, n), motion=slice_motion(s.motion, 0, n),
                                        label=s.label, meta=dict(s.meta, truncated_at=n), start=s.start, uid=s.uid))
                else:
                    dropped += s.num_frames
            if dropped:
                self.segments = keep
                self.version += 1
            return dropped

    def trim_history(self) -> None:
        """Forget segments that ended long before the playhead (memory stays bounded)."""
        with self.lock:
            limit = self.playhead - self.keep_history_frames
            while len(self.segments) > 1 and self.segments[0].end < limit:
                self.segments.pop(0)
                self.base = self.segments[0].start

    def export(self, path, upto: int | None = None) -> tuple[int, list[int]]:
        """The recorder: the timeline from its first kept frame to `upto` (default: what has
        played) as a contract NPZ - playable with procedural_conductor --clip, readable by
        seam_metrics. meta: the segments (start, label) and the seam frames, relative to the
        file. Keep enough history for this (keep_history_s=inf). Returns (frames, seams)."""
        from .kimodo_contract import pack
        with self.lock:
            end = self.tail if upto is None else max(self.base + 1, min(upto, self.tail))
            clip = self.source_frames(self.base, end)
            segs = [(s.start - self.base, s.label, bool(s.meta.get("idle"))) for s in self.segments if s.start < end]
        seams = [st for st, _l, _i in segs if st > 0]
        clip.meta = {"prompt": "timeline recording", "segments": [list(x) for x in segs], "seams": seams,
                     "fps": self.fps}
        clip.foot_contacts = np.asarray(clip.foot_contacts, dtype=np.float32)
        with open(path, "wb") as f:
            f.write(pack(clip))
        return clip.num_frames, seams

    def clear(self) -> None:
        with self.lock:
            self.segments.clear()
            self.base, self.playhead = 0, 0.0
            self.version += 1
