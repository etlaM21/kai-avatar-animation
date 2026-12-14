"""Where the seamless queue's segments come from. One interface, several sources:

    generate(request) -> Segment       request: a GenerationRequest, chained (history /
                                       closing windows) or plain; Segment: the NEW frames,
                                       raw and retargeted, ready for the timeline

SparkSegmentGenerator   the real thing: Lane (cache -> Spark -> validate -> retarget ->
                        cache write), so a chained clip is cached like any other.
MockSegmentGenerator    no Spark, no GPU: real library motion (the BVH clips), turned and
                        moved to continue the history, blended in over a few frames and
                        onto a closing window, with a configurable latency and failures.
                        Its frames are consistent (posed_joints = FK of the rotations), so
                        they pass the same adapter self-check as Kimodo's.
An ArdySegmentGenerator (ARDY-SOMA, same motion representation) would slot in here later.

Everything here runs on the scheduler's worker thread, never the player's.
"""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
from scipy.spatial.transform import Rotation as R

from procedural_animation import MODULE_ROOT
from procedural_animation.bvh_reader import read_bvh
from procedural_animation.retarget import Retargeter
from procedural_animation.source_skeletons import SourceSkeleton, to_standard_convention

from . import kimodo_contract as contract
from .kimodo_adapter import _fk, adapt, retarget as retarget_npz
from .kimodo_contract import GenerationRequest, KimodoClip, MotionWindow
from .timeline import Segment


class SegmentGenerator(Protocol):
    fps: float

    def generate(self, request: GenerationRequest) -> Segment:
        """Raises SparkUnavailable / GenerationFailed / ContractError / ValueError."""


class SparkSegmentGenerator:
    def __init__(self, lane) -> None:      # procedural_conductor.Lane
        self.lane = lane
        self.fps = float(contract.KIMODO_FPS)

    def generate(self, request: GenerationRequest) -> Segment:
        f = self.lane.fetch_detailed(request)
        if f.clip is not None and f.clip.smooth_root_pos is None:
            # A contract-v1 cache file: plays, but cannot be continued. Ask again (same key).
            f = self.lane.fetch_detailed(request, refresh=True)
        meta = dict(f.meta)
        if f.result is not None:
            meta.update(total_s=round(f.result.total_s, 3), queue_s=f.result.queue_s,
                        server_cache=f.result.server_cache)
        meta["from_cache"] = f.result is None
        return Segment(source=f.clip, motion=f.motion, label=request.prompt, meta=meta)


# ---------------------------------------------------------------------------------------
# The mock
# ---------------------------------------------------------------------------------------

MOCK_LIBRARY = sorted((MODULE_ROOT / "assets" / "kimodo" / "clips" / "kimodo-gen").glob("*.bvh"))[:6]
BLEND_FRAMES = 10


def _heading(posed: np.ndarray, rh: int, lh: int) -> np.ndarray:
    d = posed[..., rh, :] - posed[..., lh, :]
    return np.arctan2(d[..., 2], -d[..., 0])            # as Kimodo's compute_heading_angle


def _ry(phi: float) -> np.ndarray:
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class MockSegmentGenerator:
    """Stands in for Kimodo + the Spark with the same interface and plausible output.

    latency_s:  sleep per request (the worker's latency estimate learns from it)
    hook:       callable(request), run after the sleep: returns an Exception to raise, or
                None; the checks also use it to move the playhead "during" a generation
    make_clip() needs only the source skeleton (fake_kimodo_server chains with it);
    generate() also retargets, so it needs the retargeter.
    """

    def __init__(self, retargeter: Retargeter | None = None, latency_s: float = 0.0,
                 hook: Callable[[GenerationRequest], Exception | None] | None = None,
                 library: list[Path] | None = None, source: SourceSkeleton | None = None) -> None:
        if retargeter is None and source is None:
            raise ValueError("give a retargeter or a source skeleton")
        self.retargeter = retargeter
        self.latency_s = latency_s
        self.hook = hook
        self.fps = float(contract.KIMODO_FPS)
        self.paths = library if library is not None else MOCK_LIBRARY
        self._clips: dict[Path, KimodoClip] = {}
        self._lock = threading.Lock()
        self.requests: list[GenerationRequest] = []
        sk = self.source = source if source is not None else retargeter.source
        self._parents = [p - 1 for p in sk.parents[1:]]
        self._offsets = sk.rest_offsets[1:]
        names = sk.joint_names[1:]
        self._rh, self._lh = names.index("RightLeg"), names.index("LeftLeg")

    def _library_clip(self, req: GenerationRequest) -> KimodoClip:
        from .fake_kimodo_server import clip_from_bvh
        idx = int(hashlib.sha256(f"{req.prompt}|{req.seed}".encode()).hexdigest(), 16) % len(self.paths)
        path = self.paths[idx]
        with self._lock:
            if path not in self._clips:
                bvh, _conv = to_standard_convention(read_bvh(path), self.source)
                self._clips[path] = clip_from_bvh(bvh, {"prompt": path.stem})
            return self._clips[path]

    def generate(self, request: GenerationRequest) -> Segment:
        if self.retargeter is None:
            raise ValueError("this mock has no retargeter: use make_clip()")
        self.requests.append(request)
        t0 = time.perf_counter()
        if self.latency_s:
            time.sleep(self.latency_s)
        if self.hook is not None and (err := self.hook(request)) is not None:
            raise err
        clip = self.make_clip(request, t0)
        motion, _adapted = retarget_npz(clip, self.retargeter)
        return Segment(source=clip, motion=motion, label=request.prompt, meta=dict(clip.meta))

    def _standard(self, w: MotionWindow | None) -> MotionWindow | None:
        """A window in Kimodo's standard T-pose convention. Real Kimodo output always is; the
        fake server's plain clips keep their BVH file's convention, so a window cut from one
        may be native - converted here with the adapter's own detection."""
        if w is None:
            return None
        n = w.num_frames
        clip = KimodoClip(global_rot_mats=w.global_rot_mats, root_positions=w.root_positions,
                          posed_joints=w.posed_joints, foot_contacts=np.zeros((n, 6)), fps=self.fps,
                          bone_order_names=list(self.source.joint_names[1:]))
        a = adapt(clip, self.source)
        if a.convention == "standard":
            return w
        rots = np.stack([g.as_matrix() for g in a.src_global[1:]], axis=1)        # drop Root
        return MotionWindow(rots, w.root_positions, w.smooth_root_pos, w.posed_joints)

    def make_clip(self, request: GenerationRequest, t0: float | None = None) -> KimodoClip:
        """The NPZ Kimodo would return for this request (history overlap dropped), already
        through pack/unpack: same checks and float32 as a real clip."""
        t0 = time.perf_counter() if t0 is None else t0
        request.check_length()
        lib = self._library_clip(request)
        T = request.num_frames
        hist, close = self._standard(request.history), self._standard(request.closing)
        # With a history, library frame 0 stands for the history's last frame and the new
        # frames are library frames 1..T: the motion carries on rather than repeating a pose.
        first = 1 if hist is not None else 0
        # Back and forth through a clip shorter than the request (a wrap would be a jump).
        n = lib.num_frames
        k = np.arange(T + first) % max(1, 2 * n - 2)
        idx = np.where(k < n, k, 2 * n - 2 - k)
        G = lib.global_rot_mats[idx].astype(float)
        root = lib.root_positions[idx].astype(float)

        if hist is not None:
            # Turn and move the library motion so its frame 0 stands where and as the
            # history's last frame does, then fade out the remaining pose difference over
            # BLEND_FRAMES with a smoothstep (zero slope at the seam: the library's velocity
            # carries straight on). A stand-in for what Kimodo's constraints do.
            last_pos, last_rot = hist.posed_joints[-1].astype(float), hist.global_rot_mats[-1].astype(float)
            last_root = hist.root_positions[-1].astype(float)
            phi = float(_heading(last_pos, self._rh, self._lh) - _heading(lib.posed_joints[idx[0]], self._rh, self._lh))
            Ry = _ry(phi)
            G = np.einsum("ab,tjbc->tjac", Ry, G)
            root = (root - [root[0, 0], 0.0, root[0, 2]]) @ Ry.T + [last_root[0], 0.0, last_root[2]]
            # The history's own motion, carried on at its last velocity ("ghost"), eased
            # into the library motion: velocity carries across the seam.
            prev = hist.num_frames - 2 if hist.num_frames >= 2 else -1
            prev_rot = hist.global_rot_mats[prev].astype(float) if prev >= 0 else last_rot
            prev_root = hist.root_positions[prev].astype(float) if prev >= 0 else last_root
            step = (R.from_matrix(last_rot) * R.from_matrix(prev_rot).inv()).as_rotvec()   # per joint
            G, root = G[1:], root[1:]
            k = min(BLEND_FRAMES, T)
            w = _smoothstep((np.arange(k) + 1.0) / (k + 1.0))                   # ~0 at the seam -> 1
            for t in range(k):
                ghost = R.from_rotvec(step * (t + 1)) * R.from_matrix(last_rot)
                lib_t = R.from_matrix(G[t])
                G[t] = (ghost * R.from_rotvec((ghost.inv() * lib_t).as_rotvec() * w[t])).as_matrix()
                ghost_root = last_root + (last_root - prev_root) * (t + 1)
                root[t] = ghost_root * (1 - w[t]) + root[t] * w[t]
        if close is not None:
            # Ease into the closing window, then end exactly on it.
            Nc = close.num_frames
            c0, c0_root = close.global_rot_mats[0].astype(float), close.root_positions[0].astype(float)
            k = min(BLEND_FRAMES, T - Nc)
            if k > 0:
                lib_at = R.from_matrix(G[T - Nc])          # where the library would be at the window
                rot_fix = R.from_matrix(c0) * lib_at.inv()
                pos_fix = c0_root - root[T - Nc]
                ramp = _smoothstep((np.arange(k) + 1.0) / (k + 1.0))          # ~0 -> ~1
                for j, t in enumerate(range(T - Nc - k, T - Nc)):
                    G[t] = (R.from_rotvec(rot_fix.as_rotvec() * ramp[j]) * R.from_matrix(G[t])).as_matrix()
                    root[t] += pos_fix * ramp[j]
            G[T - Nc:] = close.global_rot_mats
            root[T - Nc:] = close.root_positions

        posed = _fk(G, root * 100.0, self._offsets, self._parents) / 100.0
        if close is not None:
            posed[T - close.num_frames:] = close.posed_joints     # equal up to float32 rounding
        clip = KimodoClip(global_rot_mats=G, root_positions=root, posed_joints=posed,
                          foot_contacts=np.zeros((T, 6)), smooth_root_pos=root.copy(), fps=self.fps,
                          bone_order_names=list(lib.bone_order_names),
                          meta={**request.to_json(), "generation_s": round(time.perf_counter() - t0, 3),
                                "mock_source": lib.meta.get("prompt")})
        return contract.unpack(contract.pack(clip))


def window_of(seg: Segment, start: int, n: int) -> MotionWindow:
    return MotionWindow.from_clip(seg.source, start, n)
