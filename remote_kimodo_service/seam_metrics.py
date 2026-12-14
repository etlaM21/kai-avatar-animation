"""How visible is a seam? Numbers for the junctions between generated segments.

numpy only: used on the Spark by tools/chain_offline.py, on Windows by the checks and the
queue's log. Works on Kimodo's own joint positions (metres, Kimodo's frame), so it
measures the motion itself, independent of the retarget.

At a junction between frame s-1 (end of one segment) and frame s (start of the next), it
compares the step across the junction with the steps inside the segments around it
(a window of WINDOW frames on each side, the junction itself excluded):

  speed ratio   mean joint displacement across the junction / its median inside the window
  accel ratio   the same for the second difference (a sudden change of direction shows up
                here even when the speed looks normal)
  root ratio    the same for the root's ground-plane displacement
  max jump      the largest single-joint displacement across the junction, cm
  heading       the change of facing across the junction vs its median inside, degrees

A seam is flagged when a ratio exceeds RATIO_WARN (the brief: about 2x), or any joint jumps
more than JUMP_WARN_CM in one frame. The medians get a small floor, so a near-still idle
segment does not turn sensor-level noise into a huge ratio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WINDOW = 15            # frames on each side of a junction (0.5 s at 30 fps)
RATIO_WARN = 2.0
# A hand in a fast swing moves ~10-16 cm per frame at 30 fps; a seam that teleports a joint
# by more than this in one frame is a pop whatever the speed around it.
JUMP_WARN_CM = 15.0
FLOOR_CM = 0.3         # floor for the medians (cm per frame)
FLOOR_DEG = 0.5


@dataclass
class SeamStat:
    frame: int                 # first frame of the new segment
    speed_ratio: float
    accel_ratio: float
    root_ratio: float
    max_jump_cm: float
    heading_step_deg: float
    heading_median_deg: float

    @property
    def flagged(self) -> bool:
        heading_bad = self.heading_step_deg > RATIO_WARN * max(self.heading_median_deg, FLOOR_DEG)
        return (self.speed_ratio > RATIO_WARN or self.accel_ratio > RATIO_WARN or self.root_ratio > RATIO_WARN
                or self.max_jump_cm > JUMP_WARN_CM or heading_bad)

    def line(self) -> str:
        return (f"frame {self.frame:5d}: speed x{self.speed_ratio:5.2f}  accel x{self.accel_ratio:5.2f}  "
                f"root x{self.root_ratio:5.2f}  max jump {self.max_jump_cm:6.2f} cm  "
                f"heading {self.heading_step_deg:5.2f} deg (median {self.heading_median_deg:4.2f})"
                f"{'   <-- SEAM' if self.flagged else ''}")


def heading_deg(posed_joints: np.ndarray, right_hip: int, left_hip: int) -> np.ndarray:
    """Facing per frame, as Kimodo's compute_heading_angle: from the hip line."""
    d = posed_joints[:, right_hip] - posed_joints[:, left_hip]
    return np.degrees(np.arctan2(d[:, 2], -d[:, 0]))


def _ratio(step: float, inside: np.ndarray, floor: float) -> float:
    return float(step / max(float(np.median(inside)) if inside.size else 0.0, floor))


def seam_stats(posed_joints: np.ndarray, root: np.ndarray, seams: list[int], right_hip: int,
               left_hip: int, window: int = WINDOW) -> list[SeamStat]:
    """posed_joints (T, J, 3) and root (T, 3) in metres; seams = first frames of segments."""
    p = np.asarray(posed_joints, np.float64) * 100.0
    r = np.asarray(root, np.float64)[:, [0, 2]] * 100.0
    T = p.shape[0]
    step = np.linalg.norm(np.diff(p, axis=0), axis=-1)            # (T-1, J): step i = frame i -> i+1
    speed = step.mean(axis=1)
    acc = np.linalg.norm(np.diff(p, n=2, axis=0), axis=-1).mean(axis=1)   # acc i centred on frame i+1
    root_step = np.linalg.norm(np.diff(r, axis=0), axis=-1)
    hd = np.abs((np.diff(heading_deg(p, right_hip, left_hip)) + 180.0) % 360.0 - 180.0)

    out = []
    for s in seams:
        if not 1 <= s < T:
            continue
        i = s - 1                                                  # the step across the junction
        lo, hi = max(0, i - window), min(T - 1, i + window + 1)
        inside = np.r_[lo:i, i + 1:hi]
        # The accelerations that involve the junction step are i-1 and i.
        acc_at = max(acc[i - 1] if i >= 1 else 0.0, acc[i] if i < acc.size else 0.0)
        acc_inside = np.array([acc[k] for k in range(max(0, lo - 1), min(acc.size, hi))
                               if k not in (i - 1, i)])
        out.append(SeamStat(frame=s, speed_ratio=_ratio(speed[i], speed[inside], FLOOR_CM),
                            accel_ratio=_ratio(acc_at, acc_inside, FLOOR_CM),
                            root_ratio=_ratio(root_step[i], root_step[inside], FLOOR_CM),
                            max_jump_cm=float(step[i].max()), heading_step_deg=float(hd[i]),
                            heading_median_deg=float(np.median(hd[inside])) if inside.size else 0.0))
    return out
