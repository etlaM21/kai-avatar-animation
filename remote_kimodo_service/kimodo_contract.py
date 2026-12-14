"""The NPZ that crosses the network: what the Spark service returns for one Kimodo clip.

numpy only, no package-relative imports, so the SAME file is imported by the service
on the Spark (kimodo_service.py) and by the Windows client. Change it on one side and
the other side changes with it.

The service sends raw Kimodo data and knows nothing about Manny (CLAUDE.md, procedural
invariant 5). One clip, T frames, Kimodo's 77 somaskel77 joints in Kimodo's own
`bone_order_names` order (= the BVH joints minus the `Root` wrapper):

    global_rot_mats   (T, 77, 3, 3) float32  global joint rotations, Kimodo's frame
                                             (RH, Y up, +Z forward), standard T-pose
                                             convention (identity = T-pose)
    root_positions    (T, 3)        float32  metres
    posed_joints      (T, 77, 3)    float32  metres; global joint positions. Lets the
                                             client check, by FK, that the rotations mean
                                             what it assumes (convention, transpose, root)
    foot_contacts     (T, N)        float32  as Kimodo returns them (bool -> 0/1; N = 6 from
                                             kimodo 1.0.0, not the 4 its docs state)
    smooth_root_pos   (T, 3)        float32  metres; Kimodo's own smoothed root (x, z smoothed,
                                             y kept). Contract v2, optional: needed only when
                                             this clip's frames become the next clip's history
    fps               ()            float32
    bone_order_names  (77,)         unicode
    meta_json         ()            unicode  prompt, seed, num_frames, steps, model, timings

Loaded with allow_pickle=False: nothing in the file can execute code on load.

Contract v2 (2026-12-14, docs/seamless-motion-queue.md): a request may carry a `history`
window (the last N frames before the new clip: the clip continues them seamlessly) and a
`closing` window (N frames the clip must END on: a seamless loop). Both are MotionWindows,
in world coordinates, metres. The returned clip holds only the NEW frames (the history
overlap is dropped on the Spark) and ends with the closing frames, if there are any.
A plain request (no windows) keeps exactly its v1 cache key, so cached clips stay hits.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from dataclasses import dataclass, field, replace

import numpy as np

CONTRACT_VERSION = 2
READABLE_VERSIONS = (1, 2)   # v1 clips (no smooth_root_pos) still load and play
# The cache key's own version. Stays 1: v2 only ADDS the windows to the key, so every
# plain request keeps the key - and the cached clip - it had under v1.
KEY_VERSION = 1
NUM_JOINTS = 77
DEFAULT_MODEL = "Kimodo-SOMA-RP-v1.1"
KIMODO_FPS = 30
MAX_SECONDS = 10.0           # Kimodo's limit per prompt
DEFAULT_SECONDS = 9.0
# Malte, 2026-10-09: 100 steps is unnecessary, 33 is the default (it is what he had been
# typing as `/s 33`). Measured on the GB10 for 9 s of motion: 100 steps 5.8 s, 50 steps
# 2.9 s, 25 steps 1.5 s. Shared with the Spark: its service default follows after a
# `git pull` there.
DEFAULT_STEPS = 33
# One generation is at most 10 s INCLUDING the history frames, and Kimodo's demo stays one
# frame under: N + new <= int(10 * fps) - 1. Kimodo's code enforces no limit itself (read
# from kimodo_model.py at 1aece8c), so this side does.
MAX_TOTAL_FRAMES = int(MAX_SECONDS * KIMODO_FPS) - 1
DEFAULT_HISTORY_FRAMES = 8
MAX_HISTORY_FRAMES = 10


class ContractError(ValueError):
    """The bytes are not a clip this contract describes."""


@dataclass(frozen=True, eq=False)
class MotionWindow:
    """N consecutive frames of Kimodo motion, world coordinates (Kimodo's frame: RH, Y up,
    +Z forward), metres: what a chained request continues from (history) or must end on
    (closing). posed_joints is carried for the seam measurements; the rotations, root and
    smoothed root are what the constraints are built from."""
    global_rot_mats: np.ndarray     # (N, 77, 3, 3)
    root_positions: np.ndarray      # (N, 3)
    smooth_root_pos: np.ndarray     # (N, 3)
    posed_joints: np.ndarray        # (N, 77, 3)

    _KEYS = ("global_rot_mats", "root_positions", "smooth_root_pos", "posed_joints")

    def __post_init__(self) -> None:
        for k in self._KEYS:
            object.__setattr__(self, k, np.ascontiguousarray(getattr(self, k), dtype=np.float32))
        n = self.num_frames
        if not 1 <= n <= MAX_HISTORY_FRAMES:
            raise ContractError(f"a window has {n} frames, allowed 1..{MAX_HISTORY_FRAMES}")
        _shape("window global_rot_mats", self.global_rot_mats, (n, NUM_JOINTS, 3, 3))
        _shape("window root_positions", self.root_positions, (n, 3))
        _shape("window smooth_root_pos", self.smooth_root_pos, (n, 3))
        _shape("window posed_joints", self.posed_joints, (n, NUM_JOINTS, 3))
        for k in self._KEYS:
            if not np.all(np.isfinite(getattr(self, k))):
                raise ContractError(f"window {k} contains NaN or inf")

    @property
    def num_frames(self) -> int:
        return int(self.global_rot_mats.shape[0])

    @classmethod
    def from_clip(cls, clip: "KimodoClip", start: int, n: int) -> "MotionWindow":
        """Frames start..start+n-1 of a clip; a negative start counts from the end."""
        if clip.smooth_root_pos is None:
            raise ContractError("this clip has no smooth_root_pos (contract v1): it cannot be continued; "
                                "generate it again")
        T = clip.num_frames
        start = start + T if start < 0 else start
        if not (0 <= start and start + n <= T):
            raise ContractError(f"window {start}..{start + n - 1} is outside the clip's {T} frames")
        sl = slice(start, start + n)
        return cls(clip.global_rot_mats[sl], clip.root_positions[sl], clip.smooth_root_pos[sl],
                   clip.posed_joints[sl])

    @classmethod
    def tail(cls, clip: "KimodoClip", n: int = DEFAULT_HISTORY_FRAMES) -> "MotionWindow":
        return cls.from_clip(clip, -n, n)

    @classmethod
    def head(cls, clip: "KimodoClip", n: int = DEFAULT_HISTORY_FRAMES) -> "MotionWindow":
        return cls.from_clip(clip, 0, n)

    def digest(self) -> str:
        """SHA-256 of the float32 bytes: identical windows, identical key, on both sides."""
        h = hashlib.sha256()
        for k in self._KEYS:
            a = getattr(self, k)
            h.update(f"{k}{a.shape}".encode())
            h.update(a.tobytes())
        return h.hexdigest()

    def to_b64(self) -> str:
        buf = io.BytesIO()
        np.savez_compressed(buf, **{k: getattr(self, k) for k in self._KEYS})
        return base64.b64encode(buf.getvalue()).decode("ascii")

    @classmethod
    def from_b64(cls, text: str) -> "MotionWindow":
        try:
            raw = base64.b64decode(text, validate=True)
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                return cls(**{k: z[k] for k in cls._KEYS})
        except ContractError:
            raise
        except Exception as e:  # binascii.Error, BadZipFile, KeyError, ...
            raise ContractError(f"not a readable motion window ({type(e).__name__}: {e})") from None


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    seed: int
    num_frames: int     # NEW frames returned (after the history; the closing frames included)
    steps: int = DEFAULT_STEPS
    model: str = DEFAULT_MODEL
    # Contract v2. Compared by identity in __eq__; cache_key() compares them by content.
    history: MotionWindow | None = field(default=None, compare=False)
    closing: MotionWindow | None = field(default=None, compare=False)

    @property
    def history_frames(self) -> int:
        return self.history.num_frames if self.history is not None else 0

    @property
    def total_frames(self) -> int:
        """What Kimodo generates in one call: the history overlap plus the new frames."""
        return self.history_frames + self.num_frames

    def check_length(self) -> None:
        if self.total_frames > MAX_TOTAL_FRAMES and (self.history or self.closing):
            raise ValueError(f"{self.history_frames} history + {self.num_frames} new frames = "
                             f"{self.total_frames}, more than Kimodo's {MAX_TOTAL_FRAMES} per generation")
        if self.closing is not None and self.closing.num_frames > self.num_frames:
            raise ValueError(f"the closing window ({self.closing.num_frames} frames) is longer than the clip")

    def chained(self, history: MotionWindow | None = None,
                closing: MotionWindow | None = None) -> "GenerationRequest":
        return replace(self, history=history, closing=closing)

    @staticmethod
    def normalize_prompt(prompt: str) -> str:
        # Whitespace never changes what the text encoder sees in a way we care about,
        # and it would otherwise split one clip into several cache entries.
        return " ".join(prompt.split())

    @classmethod
    def build(cls, prompt: str, seed: int, seconds: float = DEFAULT_SECONDS,
              steps: int = DEFAULT_STEPS, model: str = DEFAULT_MODEL) -> "GenerationRequest":
        prompt = cls.normalize_prompt(prompt)
        if not prompt:
            raise ValueError("empty prompt")
        if not 0.0 < seconds <= MAX_SECONDS:
            raise ValueError(f"seconds must be in (0, {MAX_SECONDS:g}], got {seconds:g}")
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        return cls(prompt=prompt, seed=int(seed), num_frames=max(1, round(seconds * KIMODO_FPS)),
                   steps=int(steps), model=model)

    def cache_key(self) -> str:
        """Same on both sides: the client's disk cache and the service's result cache.
        A chained request adds its windows' content; a plain one keeps its v1 key."""
        fields = {"v": KEY_VERSION, "model": self.model, "prompt": self.prompt,
                  "seed": self.seed, "num_frames": self.num_frames, "steps": self.steps}
        if self.history is not None:
            fields["history"] = self.history.digest()
        if self.closing is not None:
            fields["closing"] = self.closing.digest()
        canon = json.dumps(fields, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()

    def to_json(self) -> dict:
        """The request's parameters, without motion data: for meta_json and saved sequences.
        A chained request says how long its windows are and which ones they were."""
        d = {"prompt": self.prompt, "seed": self.seed, "num_frames": self.num_frames,
             "steps": self.steps, "model": self.model}
        if self.history is not None:
            d["history_frames"] = self.history.num_frames
            d["history_digest"] = self.history.digest()[:12]
        if self.closing is not None:
            d["closing_frames"] = self.closing.num_frames
            d["closing_digest"] = self.closing.digest()[:12]
        return d

    def to_wire(self) -> dict:
        """The HTTP body: the parameters plus the windows themselves (base64 NPZ)."""
        d = {"prompt": self.prompt, "seed": self.seed, "num_frames": self.num_frames,
             "steps": self.steps, "model": self.model}
        if self.history is not None:
            d["history"] = self.history.to_b64()
        if self.closing is not None:
            d["closing"] = self.closing.to_b64()
        return d


@dataclass
class KimodoClip:
    global_rot_mats: np.ndarray
    root_positions: np.ndarray
    posed_joints: np.ndarray
    foot_contacts: np.ndarray
    fps: float
    bone_order_names: list[str]
    meta: dict = field(default_factory=dict)
    smooth_root_pos: np.ndarray | None = None    # contract v2; None for v1 and BVH-derived clips

    @property
    def num_frames(self) -> int:
        return int(self.global_rot_mats.shape[0])


def pack(clip: KimodoClip) -> bytes:
    meta = dict(clip.meta)
    meta["contract_version"] = CONTRACT_VERSION
    arrays = dict(
        global_rot_mats=np.asarray(clip.global_rot_mats, dtype=np.float32),
        root_positions=np.asarray(clip.root_positions, dtype=np.float32),
        posed_joints=np.asarray(clip.posed_joints, dtype=np.float32),
        foot_contacts=np.asarray(clip.foot_contacts, dtype=np.float32),
        fps=np.float32(clip.fps),
        bone_order_names=np.array(clip.bone_order_names, dtype=str),
        meta_json=np.array(json.dumps(meta)),
    )
    if clip.smooth_root_pos is not None:
        arrays["smooth_root_pos"] = np.asarray(clip.smooth_root_pos, dtype=np.float32)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _shape(name: str, arr: np.ndarray, expected: tuple) -> None:
    if arr.ndim != len(expected) or any(e is not None and a != e for a, e in zip(arr.shape, expected)):
        raise ContractError(f"{name} has shape {arr.shape}, expected {expected} (None = any)")


def unpack(data: bytes) -> KimodoClip:
    """Structural checks only (keys, shapes, finite values). Whether the rotations mean
    what the retarget assumes is checked by FK on the Windows side (kimodo_adapter)."""
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
    except Exception as e:  # zipfile.BadZipFile, ValueError, EOFError, ...
        raise ContractError(f"not a readable NPZ ({type(e).__name__}: {e})") from None

    required = ("global_rot_mats", "root_positions", "posed_joints", "foot_contacts",
                "fps", "bone_order_names", "meta_json")
    missing = [k for k in required if k not in arrays]
    if missing:
        raise ContractError(f"missing keys: {', '.join(missing)}")

    rots = arrays["global_rot_mats"]
    _shape("global_rot_mats", rots, (None, NUM_JOINTS, 3, 3))
    T = rots.shape[0]
    if T < 1:
        raise ContractError("clip has no frames")
    _shape("root_positions", arrays["root_positions"], (T, 3))
    _shape("posed_joints", arrays["posed_joints"], (T, NUM_JOINTS, 3))
    _shape("foot_contacts", arrays["foot_contacts"], (T, None))
    names = [str(n) for n in arrays["bone_order_names"]]
    if len(names) != NUM_JOINTS:
        raise ContractError(f"{len(names)} bone names, expected {NUM_JOINTS}")
    for k in ("global_rot_mats", "root_positions", "posed_joints"):
        if not np.all(np.isfinite(arrays[k])):
            raise ContractError(f"{k} contains NaN or inf")
    fps = float(arrays["fps"])
    if not fps > 0:
        raise ContractError(f"fps is {fps}")
    try:
        meta = json.loads(str(arrays["meta_json"]))
    except json.JSONDecodeError as e:
        raise ContractError(f"meta_json is not JSON: {e}") from None
    if meta.get("contract_version") not in READABLE_VERSIONS:
        raise ContractError(f"contract version {meta.get('contract_version')}, expected one of {READABLE_VERSIONS}")
    smooth = arrays.get("smooth_root_pos")
    if smooth is not None:
        _shape("smooth_root_pos", smooth, (T, 3))
        if not np.all(np.isfinite(smooth)):
            raise ContractError("smooth_root_pos contains NaN or inf")
        smooth = smooth.astype(np.float64)

    return KimodoClip(global_rot_mats=rots.astype(np.float64), root_positions=arrays["root_positions"].astype(np.float64),
                      posed_joints=arrays["posed_joints"].astype(np.float64),
                      foot_contacts=arrays["foot_contacts"], fps=fps, bone_order_names=names, meta=meta,
                      smooth_root_pos=smooth)
