"""Chained generation: a new Kimodo clip that continues a history window and/or ends on a
closing window, so consecutive clips (and loops) have no seam. docs/seamless-motion-queue.md.

The principle (Malte's brief, 2026-12-14): the last N frames before the new clip become
full-body + end-effector constraints on frames 0..N-1 of an ordinary SINGLE-prompt call.
`multi_prompt` is never used. A closing window becomes the same constraints on the last
frames, which is how a block loops onto itself or onto the first block.

The coordinate handling follows Kimodo's own Kimodo._multiprompt (kimodo/model/
kimodo_model.py at 1aece8c, read 2026-12-14, not called):
  - the history is moved so the smoothed root XZ of its first frame sits at the origin;
  - first_heading_angle = the heading of history frame 0 (compute_heading_angle(...)[:, 0]);
  - N + new frames are generated, then translated back by the same XZ - a translation
    only: the heading is already set by first_heading_angle.
A closing window is shifted by the same XZ offset, so it stays where it is in the world.

Split in two so the bookkeeping is testable without Kimodo or a GPU:
  generate_segment()  numpy only: offsets, frame indices, the overlap drop, the measured
                      errors. procedural_checks.py drives it with a stub backend.
  KimodoBackend       the only code that touches torch and kimodo (lazy imports). Runs on
                      the Spark, inside the service's worker thread or the offline tool.

The installed kimodo package is imported and wrapped, never modified.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

try:  # the service imports this file as a top-level module, Windows as part of the package
    from .kimodo_contract import GenerationRequest, MotionWindow
except ImportError:
    from kimodo_contract import GenerationRequest, MotionWindow  # type: ignore[no-redef]

# The end effectors whose rotations carry over (Kimodo._multiprompt uses the same four).
# The full-body set constrains joint POSITIONS only (constraints.py, update_constraints).
END_EFFECTORS = ["LeftHand", "RightHand", "LeftFoot", "RightFoot"]
# The history's own FK through Kimodo's 30-joint skeleton must land on the 77-joint
# posed_joints it came from. float32 metres over a chain: ~1e-5 m. A convention slip or a
# transposed rotation misses by decimetres. 1 cm, as a refusal threshold.
TOL_WINDOW_FK_M = 0.01
# Except these: in Kimodo's 30-joint skeleton the hand end joints hang straight off the
# hand (T-pose offsets), while the 77-joint output puts the fingertips through the fixed
# relaxed-hands pose. Measured on the real fixture (kimodo_real_turn_around_2s.npz):
# MiddleEnd 6.02 / 4.85 cm, ThumbEnd 3.05 / 2.29 cm (left / right), constant - the first
# Spark run refused on exactly 6.02 cm (2026-12-14). The constraint is right as it is: it
# carries the 30-joint data the model itself predicts. These are reported, not refused.
HAND_END_JOINTS = ("LeftHandThumbEnd", "LeftHandMiddleEnd", "RightHandThumbEnd", "RightHandMiddleEnd")

OUTPUT_KEYS = ("global_rot_mats", "root_positions", "posed_joints", "smooth_root_pos", "foot_contacts")


class ChainError(ValueError):
    """The request's windows cannot be turned into constraints (one-line message)."""


class ChainBackend(Protocol):
    fps: float

    def window_constraints(self, window: MotionWindow, frame_indices: list[int],
                           with_heading: bool) -> tuple[list, float | None]:
        """Constraint sets pinning `window` (already shifted) onto `frame_indices`, and
        the heading of its first frame if asked for."""

    def generate(self, prompt: str, num_frames: int, steps: int, constraints: list,
                 heading: float | None) -> dict[str, np.ndarray]:
        """One single-prompt call; numpy arrays without a batch dimension (OUTPUT_KEYS)."""


@dataclass
class SegmentInfo:
    history_frames: int = 0
    closing_frames: int = 0
    total_frames: int = 0
    origin_xz_m: list[float] = field(default_factory=lambda: [0.0, 0.0])
    heading_deg: float | None = None
    # How exactly the clip reproduces its windows (max joint distance, cm). Post-processing
    # is what should bring these to ~0; they are the first seam measurement.
    history_error_cm: float | None = None
    closing_error_cm: float | None = None
    # The windows' constraint FK vs their own posed_joints (KimodoBackend): body joints,
    # and the hand end joints apart (see HAND_END_JOINTS).
    window_fk_body_cm: float | None = None
    window_fk_hand_end_cm: float | None = None
    constraints_s: float = 0.0
    model_s: float = 0.0

    def to_meta(self) -> dict:
        out = {"history_frames": self.history_frames, "closing_frames": self.closing_frames,
               "total_frames": self.total_frames, "constraints_s": round(self.constraints_s, 3),
               "model_s": round(self.model_s, 3)}
        if self.history_frames:
            out["origin_xz_m"] = [round(v, 5) for v in self.origin_xz_m]
            out["heading_deg"] = None if self.heading_deg is None else round(self.heading_deg, 3)
            out["history_error_cm"] = _round(self.history_error_cm)
        if self.closing_frames:
            out["closing_error_cm"] = _round(self.closing_error_cm)
        if self.window_fk_body_cm is not None:
            out["window_fk_body_cm"] = _round(self.window_fk_body_cm)
            out["window_fk_hand_end_cm"] = _round(self.window_fk_hand_end_cm)
        return out


def _round(v: float | None) -> float | None:
    return None if v is None else round(v, 4)


def shifted(window: MotionWindow, dxz: np.ndarray) -> MotionWindow:
    """The same frames, moved by (dx, dz) on the ground; rotations and heights untouched."""
    d3 = np.array([dxz[0], 0.0, dxz[1]], dtype=np.float32)
    return MotionWindow(global_rot_mats=window.global_rot_mats, root_positions=window.root_positions + d3,
                        smooth_root_pos=window.smooth_root_pos + d3, posed_joints=window.posed_joints + d3)


def _max_dist_cm(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, np.float64) - np.asarray(b, np.float64), axis=-1).max() * 100.0)


def generate_segment(backend: ChainBackend, req: GenerationRequest) -> tuple[dict[str, np.ndarray], SegmentInfo]:
    """The new frames of a chained request, in world coordinates, metres.

    Returns req.num_frames frames: the history overlap is dropped (it reproduces frames
    that are already in the buffer or already played); a closing window's frames are kept
    at the end. Raises ChainError / ValueError with a one-line message."""
    req.check_length()
    hist, close = req.history, req.closing
    N = hist.num_frames if hist is not None else 0
    total = N + req.num_frames
    info = SegmentInfo(history_frames=N, closing_frames=close.num_frames if close is not None else 0,
                       total_frames=total)

    # The XZ origin: the smoothed root of history frame 0, as in Kimodo._multiprompt.
    origin = np.zeros(2)
    if hist is not None:
        origin = hist.smooth_root_pos[0, [0, 2]].astype(np.float64)
        info.origin_xz_m = [float(origin[0]), float(origin[1])]

    if hasattr(backend, "window_fk_cm"):
        backend.window_fk_cm = None
    t0 = time.perf_counter()
    constraints: list = []
    heading = None
    if hist is not None:
        cs, heading = backend.window_constraints(shifted(hist, -origin), list(range(N)), with_heading=True)
        constraints += cs
        info.heading_deg = None if heading is None else float(np.degrees(heading))
    if close is not None:
        Nc = close.num_frames
        cs, _ = backend.window_constraints(shifted(close, -origin), list(range(total - Nc, total)),
                                           with_heading=False)
        constraints += cs
    info.constraints_s = time.perf_counter() - t0
    fk = getattr(backend, "window_fk_cm", None)      # (body, hand ends) worst over the windows
    if fk is not None:
        info.window_fk_body_cm, info.window_fk_hand_end_cm = fk

    t0 = time.perf_counter()
    out = backend.generate(req.prompt, total, req.steps, constraints, heading)
    info.model_s = time.perf_counter() - t0
    out = {k: np.asarray(out[k]) for k in OUTPUT_KEYS}
    if out["global_rot_mats"].shape[0] != total:
        raise ChainError(f"the model returned {out['global_rot_mats'].shape[0]} frames, asked for {total}")

    # Back to world coordinates: a translation only (Kimodo._multiprompt does the same).
    for k in ("root_positions", "smooth_root_pos", "posed_joints"):
        a = out[k].astype(np.float64)
        a[..., 0] += origin[0]
        a[..., 2] += origin[1]
        out[k] = a

    if hist is not None:
        info.history_error_cm = _max_dist_cm(out["posed_joints"][:N], hist.posed_joints)
    if close is not None:
        info.closing_error_cm = _max_dist_cm(out["posed_joints"][-close.num_frames:], close.posed_joints)
    return {k: v[N:] for k, v in out.items()}, info


class KimodoBackend:
    """The real thing: Kimodo's constraint sets built through their JSON-dict path, which
    converts the 77-joint data to the model's 30-joint skeleton and runs FK
    (constraints.py, from_dict, at 1aece8c)."""

    def __init__(self, model, cfg_weight=(2.0, 2.0), cfg_type: str | None = None) -> None:
        self.model = model
        self.fps = float(model.fps)
        self.cfg_weight = list(cfg_weight)
        self.cfg_type = cfg_type
        self.window_fk_cm: tuple[float, float] | None = None   # set per request by generate_segment's calls

    def window_constraints(self, window: MotionWindow, frame_indices: list[int],
                           with_heading: bool) -> tuple[list, float | None]:
        import torch
        from kimodo.constraints import EndEffectorConstraintSet, FullBodyConstraintSet
        from kimodo.geometry import matrix_to_axis_angle
        from kimodo.motion_rep.feature_utils import compute_heading_angle

        skel77 = self.model.output_skeleton       # Kimodo's 77-joint output skeleton
        skel30 = self.model.skeleton              # what the model predicts on
        # Our NPZ carries GLOBAL rotations; Kimodo's fk composes global = parent_global @ local
        # with plain offsets, so locals come back exactly through its own helper
        # (skeleton/transforms.py, global_rots_to_local_rots: parent^T @ global).
        glob = torch.from_numpy(window.global_rot_mats.copy())
        local = skel77.global_rots_to_local_rots(glob)
        d = {"frame_indices": list(frame_indices),
             "local_joints_rot": matrix_to_axis_angle(local).cpu().numpy().astype(np.float32),
             "root_positions": window.root_positions.astype(np.float32),
             "smooth_root_2d": window.smooth_root_pos[:, [0, 2]].astype(np.float32)}
        fb = FullBodyConstraintSet.from_dict(skel30, d)
        ee = EndEffectorConstraintSet.from_dict(skel30, {**d, "joint_names": list(END_EFFECTORS)})

        # Proof that the constraint means the window: from_dict's FK (30 joints) must land
        # on the window's own 77-joint positions, joint by joint name.
        fk = fb.global_joints_positions.detach().cpu().numpy()
        names30 = list(skel30.bone_order_names)
        idx77 = [list(skel77.bone_order_names).index(n) for n in names30]
        per_joint = np.linalg.norm(fk - window.posed_joints[:, idx77], axis=-1).max(axis=0)   # (30,)
        ends = np.array([n in HAND_END_JOINTS for n in names30])
        body_err = float(per_joint[~ends].max())
        end_err = float(per_joint[ends].max()) if ends.any() else 0.0
        if body_err > TOL_WINDOW_FK_M:
            worst = names30[int(np.argmax(np.where(ends, -1.0, per_joint)))]
            raise ChainError(f"the window's constraint FK misses its posed_joints by {body_err * 100:.2f} cm "
                             f"at {worst} (rotation convention?)")
        prev = self.window_fk_cm or (0.0, 0.0)
        self.window_fk_cm = (max(prev[0], body_err * 100), max(prev[1], end_err * 100))

        heading = None
        if with_heading:
            # [B, T] in practice (its docstring says [B]); frame 0 as in Kimodo._multiprompt.
            h = compute_heading_angle(fb.global_joints_positions[None], skel30)[:, 0]
            heading = float(h.reshape(-1)[0])
        return [fb, ee], heading

    def _device(self):
        dev = getattr(self.model, "device", None)
        if dev is not None:
            return dev
        try:
            return next(self.model.parameters()).device
        except (AttributeError, StopIteration):
            return "cpu"

    def generate(self, prompt: str, num_frames: int, steps: int, constraints: list,
                 heading: float | None) -> dict[str, np.ndarray]:
        import torch
        kwargs = {}
        if heading is not None:
            # Kimodo._multiprompt passes a tensor of shape [B]; one sample here.
            kwargs["first_heading_angle"] = torch.tensor([heading], dtype=torch.float32, device=self._device())
        with torch.no_grad():
            # prompts as a ONE-ELEMENT LIST, not a str. Upstream bug (kimodo 1.0.0, ~/kimodo-src
            # 1aece8c): with a single str prompt __call__ squeezes the batch dimension away and
            # then still runs post-processing, which asserts a batch dimension
            # (kimodo/model/kimodo_model.py:542 -> kimodo/postprocess.py:214, "local_rot_mats
            # should be 5D"; hit on the Spark 2026-12-14). A list keeps the batch of 1 - the
            # same call shape the plain path in kimodo_service.py has always used - and the
            # batch is stripped below. A flat constraint_lst is shared across the batch.
            out = self.model([prompt], num_frames, num_denoising_steps=steps, constraint_lst=constraints,
                             cfg_weight=self.cfg_weight, cfg_type=self.cfg_type,
                             post_processing=True,      # foot skate + exact constraints (invariant 11)
                             return_numpy=True, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        res = {}
        for k in OUTPUT_KEYS:
            a = out[k]
            if hasattr(a, "detach"):
                a = a.detach().float().cpu().numpy()
            a = np.asarray(a)
            # The batch of 1 from the list prompt above.
            if a.ndim >= 2 and a.shape[0] == 1 and a.shape[1] == num_frames:
                a = a[0]
            res[k] = a
        return res
