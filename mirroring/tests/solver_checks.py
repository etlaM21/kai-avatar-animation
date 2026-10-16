"""
Offline acceptance checks for pose_solver.py - no camera needed.

    ..\\venv\\Scripts\\python.exe tests\\solver_checks.py                   # checks 1+2, plus every recordings/*.npz
    ..\\venv\\Scripts\\python.exe tests\\solver_checks.py some_capture.npz  # checks 1+2, plus that file

Record a capture with:  ..\\venv\\Scripts\\python.exe conductor.py --debug --camera 1 --record recordings\\name.npz

1. Rest-pose identity. The rig's own bind pose, expressed as MediaPipe landmarks,
   must solve back to BIND_POSES (22 body bones) and each finger's bind rotation
   (38 finger bones).
2. Bind-pose FK is upright and symmetric (body and fingers).
3. Absolute direction error on a real capture: forward-kinematic the solver's
   OUTPUT and compare each bone's 3D direction against the performer's, in
   absolute component-space terms - never relative to the spine, which is
   invariant to body roll and would hide a tilt bug.

Ground truth here is deliberately NOT read from the solver's own tables
(BONE_AIM / FINGER_AIM). If the solver mapped a bone to the wrong landmark pair,
checking it against that same pair would pass by construction. The anatomical
correspondence below (which MediaPipe joint sits where on Manny) is defined
independently, so a mis-mapped bone shows up as error.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT.parent))   # the module root: live_link/

from landmark_recorder import Landmark, load_recording, to_landmarks  # noqa: E402
from live_link.face import LiveLinkFaceEncoder, head_rotation_to_curves  # noqa: E402
from live_link.subjects import LIVE_TRACKING  # noqa: E402
from mediapipe_pose_capture import PoseLandmark as P  # noqa: E402
from pose_solver import (  # noqa: E402
    BIND_POSES, BONE_NAMES, FINGER_AIM, FINGER_CHAIN, FULL_CHAIN, PTS_TO_COMPONENT, ROOT_MAX_STEP_CM,
    PoseSolver,
    HandLandmark as H,
)

TOL_DEG = 1e-3

# ---------------------------------------------------------------------------
# Independent anatomical correspondence: MediaPipe joint -> Manny joint.
# ---------------------------------------------------------------------------

# Body: (bone, from-landmark, to-landmark). Direction of bone = joint(bone) -> joint(child).
BODY_TRUTH: list[tuple[str, P, P]] = [
    ("upperarm_l", P.LEFT_SHOULDER, P.LEFT_ELBOW),
    ("lowerarm_l", P.LEFT_ELBOW, P.LEFT_WRIST),
    ("upperarm_r", P.RIGHT_SHOULDER, P.RIGHT_ELBOW),
    ("lowerarm_r", P.RIGHT_ELBOW, P.RIGHT_WRIST),
    ("thigh_l", P.LEFT_HIP, P.LEFT_KNEE),
    ("calf_l", P.LEFT_KNEE, P.LEFT_ANKLE),
    ("foot_l", P.LEFT_ANKLE, P.LEFT_FOOT_INDEX),
    ("thigh_r", P.RIGHT_HIP, P.RIGHT_KNEE),
    ("calf_r", P.RIGHT_KNEE, P.RIGHT_ANKLE),
    ("foot_r", P.RIGHT_ANKLE, P.RIGHT_FOOT_INDEX),
]
BODY_CHILD = {"upperarm_l": "lowerarm_l", "lowerarm_l": "hand_l", "upperarm_r": "lowerarm_r",
              "lowerarm_r": "hand_r", "thigh_l": "calf_l", "calf_l": "foot_l", "foot_l": "ball_l",
              "thigh_r": "calf_r", "calf_r": "foot_r", "foot_r": "ball_r"}

# Hand: MediaPipe hand landmark -> the Manny bone whose HEAD (start) sits at that joint.
# Manny's thumb_01 is the thumb metacarpal, so it starts at the CMC joint.
# WRIST sits at hand_l/hand_r. Each finger's MCP is where its _01 bone starts.
# TIPs have no bone; they're handled as "end of the last phalanx".
HAND_JOINT_AT: dict[H, str] = {
    H.WRIST: "hand",
    H.THUMB_CMC: "thumb_01", H.THUMB_MCP: "thumb_02", H.THUMB_IP: "thumb_03",
    H.INDEX_FINGER_MCP: "index_01", H.INDEX_FINGER_PIP: "index_02", H.INDEX_FINGER_DIP: "index_03",
    H.MIDDLE_FINGER_MCP: "middle_01", H.MIDDLE_FINGER_PIP: "middle_02", H.MIDDLE_FINGER_DIP: "middle_03",
    H.RING_FINGER_MCP: "ring_01", H.RING_FINGER_PIP: "ring_02", H.RING_FINGER_DIP: "ring_03",
    H.PINKY_MCP: "pinky_01", H.PINKY_PIP: "pinky_02", H.PINKY_DIP: "pinky_03",
}
HAND_TIP_OF: dict[H, str] = {H.THUMB_TIP: "thumb_03", H.INDEX_FINGER_TIP: "index_03",
                             H.MIDDLE_FINGER_TIP: "middle_03", H.RING_FINGER_TIP: "ring_03",
                             H.PINKY_TIP: "pinky_03"}
# Phalanx (bone) -> (from, to) landmark pair along it. Metacarpals are omitted:
# MediaPipe has no landmark at a metacarpal's base (see pose_solver.py).
FINGER_TRUTH: dict[str, tuple[H, H]] = {
    "thumb_01": (H.THUMB_CMC, H.THUMB_MCP),
    "thumb_02": (H.THUMB_MCP, H.THUMB_IP),
    "thumb_03": (H.THUMB_IP, H.THUMB_TIP),
    "index_01": (H.INDEX_FINGER_MCP, H.INDEX_FINGER_PIP),
    "index_02": (H.INDEX_FINGER_PIP, H.INDEX_FINGER_DIP),
    "index_03": (H.INDEX_FINGER_DIP, H.INDEX_FINGER_TIP),
    "middle_01": (H.MIDDLE_FINGER_MCP, H.MIDDLE_FINGER_PIP),
    "middle_02": (H.MIDDLE_FINGER_PIP, H.MIDDLE_FINGER_DIP),
    "middle_03": (H.MIDDLE_FINGER_DIP, H.MIDDLE_FINGER_TIP),
    "ring_01": (H.RING_FINGER_MCP, H.RING_FINGER_PIP),
    "ring_02": (H.RING_FINGER_PIP, H.RING_FINGER_DIP),
    "ring_03": (H.RING_FINGER_DIP, H.RING_FINGER_TIP),
    "pinky_01": (H.PINKY_MCP, H.PINKY_PIP),
    "pinky_02": (H.PINKY_PIP, H.PINKY_DIP),
    "pinky_03": (H.PINKY_DIP, H.PINKY_TIP),
}
FINGER_TIP_LEN_CM = {"thumb_03": 2.5, "index_03": 2.2, "middle_03": 2.3, "ring_03": 2.2, "pinky_03": 2.0}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return float("nan")
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))


def quat_angle_deg(q1: dict, q2: dict) -> float:
    a = R.from_quat([q1["x"], q1["y"], q1["z"], q1["w"]])
    b = R.from_quat([q2["x"], q2["y"], q2["z"], q2["w"]])
    return math.degrees((a.inv() * b).magnitude())


def comp_to_landmark(p: np.ndarray) -> Landmark:
    """Inverse of PoseSolver._convert_landmarks_to_ue_space + PTS_TO_COMPONENT."""
    fwd, right, up = PTS_TO_COMPONENT.T @ p
    return Landmark(x=-right / 100.0, y=-up / 100.0, z=-fwd / 100.0)


def landmarks_to_comp(lms: list) -> np.ndarray:
    """Landmark list -> (n, 3) component-space cm, the solver's own convention."""
    pts = np.array([[-lm.z * 100.0, -lm.x * 100.0, -lm.y * 100.0] for lm in lms])
    return pts @ PTS_TO_COMPONENT.T


def fk_body(solver: PoseSolver, bones: list) -> tuple[dict[str, R], dict[str, np.ndarray]]:
    """Forward kinematics of the solver's 22-bone OUTPUT over the full 25-bone
    chain. Unstreamed bones (spine_03/05, neck_02) sit at bind pose, exactly as
    Unreal holds them."""
    out = {b.name: b for b in bones}
    g_rot: dict[str, R] = {}
    g_pos: dict[str, np.ndarray] = {}
    for i, (name, parent, _rot, off) in enumerate(FULL_CHAIN):
        if name in out:
            q = out[name].rotation
            local = R.from_quat([q["x"], q["y"], q["z"], q["w"]])
        else:
            local = solver.full_bind[i]
        if parent == -1:
            p = out[name].position
            g_rot[name] = local
            g_pos[name] = np.array([p["x"], p["y"], p["z"]])
        else:
            pname = FULL_CHAIN[parent][0]
            g_rot[name] = g_rot[pname] * local
            g_pos[name] = g_pos[pname] + g_rot[pname].apply(np.asarray(off, dtype=float))
    return g_rot, g_pos


def fk_hand(solver: PoseSolver, side: str, hand_rot: R, hand_pos: np.ndarray,
            finger_bones: list) -> tuple[dict[str, R], dict[str, np.ndarray]]:
    out = {b.name: b for b in finger_bones}
    g_rot = {f"hand{side}": hand_rot}
    g_pos = {f"hand{side}": hand_pos}
    for name, parent, _rot, off in FINGER_CHAIN:
        if not name.endswith(side):
            continue
        q = out[name].rotation
        g_rot[name] = g_rot[parent] * R.from_quat([q["x"], q["y"], q["z"], q["w"]])
        g_pos[name] = g_pos[parent] + g_rot[parent].apply(np.asarray(off, dtype=float))
    return g_rot, g_pos


def bone_axis(name: str) -> np.ndarray:
    # Manny's left-side bones point down +X, right-side down -X (see BIND_POSITIONS).
    return np.array([-1.0, 0.0, 0.0]) if name.endswith("_r") else np.array([1.0, 0.0, 0.0])


def rest_palm_normal_local(solver: PoseSolver, side: str) -> np.ndarray:
    """Palm normal of the rig's rest hand, expressed in hand-local space. Built with
    the same formula as the measured one, so L/R handedness cancels out."""
    w = solver.finger_rest_pos[f"hand{side}"]
    n = np.cross(solver.finger_rest_pos[f"index_01{side}"] - w, solver.finger_rest_pos[f"pinky_01{side}"] - w)
    return solver.finger_rest_global[f"hand{side}"].inv().apply(n / np.linalg.norm(n))


# ---------------------------------------------------------------------------
# Synthetic bind pose as MediaPipe landmarks
# ---------------------------------------------------------------------------

def synth_pose(solver: PoseSolver, anatomical: bool = False) -> list[Landmark]:
    """anatomical=False puts the pose INDEX/PINKY/THUMB points on the hand bone's
    own axis (what the solver's aim assumes); True puts them at the rig's real
    knuckle/thumb positions, to measure how far that assumption is off."""
    pos = {n: solver.rest_pos[i] for i, n in enumerate(solver.full_names)}
    fwd, left = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    head = pos["head"] + up * 8.0
    at: dict[P, np.ndarray] = {
        P.LEFT_SHOULDER: pos["upperarm_l"], P.RIGHT_SHOULDER: pos["upperarm_r"],
        P.LEFT_ELBOW: pos["lowerarm_l"], P.RIGHT_ELBOW: pos["lowerarm_r"],
        P.LEFT_WRIST: pos["hand_l"], P.RIGHT_WRIST: pos["hand_r"],
        P.LEFT_HIP: pos["thigh_l"], P.RIGHT_HIP: pos["thigh_r"],
        P.LEFT_KNEE: pos["calf_l"], P.RIGHT_KNEE: pos["calf_r"],
        P.LEFT_ANKLE: pos["foot_l"], P.RIGHT_ANKLE: pos["foot_r"],
        P.LEFT_FOOT_INDEX: pos["ball_l"], P.RIGHT_FOOT_INDEX: pos["ball_r"],
        P.LEFT_HEEL: pos["foot_l"] - fwd * 5.0, P.RIGHT_HEEL: pos["foot_r"] - fwd * 5.0,
        # Face points: a plausible head, looking straight ahead along +Y.
        P.NOSE: head + fwd * 10.0,
        P.LEFT_EAR: head + left * 7.0, P.RIGHT_EAR: head - left * 7.0,
        P.LEFT_EYE: head + fwd * 8.0 + left * 3.0 + up * 3.0,
        P.RIGHT_EYE: head + fwd * 8.0 - left * 3.0 + up * 3.0,
        P.LEFT_EYE_INNER: head + fwd * 8.5 + left * 1.5 + up * 3.0,
        P.RIGHT_EYE_INNER: head + fwd * 8.5 - left * 1.5 + up * 3.0,
        P.LEFT_EYE_OUTER: head + fwd * 7.5 + left * 4.5 + up * 3.0,
        P.RIGHT_EYE_OUTER: head + fwd * 7.5 - left * 4.5 + up * 3.0,
        P.MOUTH_LEFT: head + fwd * 9.0 + left * 2.5 - up * 5.0,
        P.MOUTH_RIGHT: head + fwd * 9.0 - left * 2.5 - up * 5.0,
    }
    for side in ("l", "r"):
        hp = solver.finger_rest_pos
        index, pinky, thumb = ((P.LEFT_INDEX, P.LEFT_PINKY, P.LEFT_THUMB) if side == "l"
                               else (P.RIGHT_INDEX, P.RIGHT_PINKY, P.RIGHT_THUMB))
        if anatomical:
            at[index], at[pinky], at[thumb] = hp[f"index_01_{side}"], hp[f"pinky_01_{side}"], hp[f"thumb_03_{side}"]
        else:
            axis = solver.rest_global[solver.full_idx[f"hand_{side}"]].apply(bone_axis(f"hand_{side}"))
            at[index] = at[pinky] = at[thumb] = pos[f"hand_{side}"] + axis * 8.0
    return [comp_to_landmark(at[lm]) for lm in P]


SYNTH_FRAME = (1920, 1080)


def synth_face(solver: PoseSolver, turn: R | None = None) -> list[Landmark]:
    """A 478-point face mesh (image-normalised, like Holistic's) whose basis points
    describe a head looking along the rig's rest axes, optionally rotated by `turn`
    (component space). Points the solver doesn't read sit at the head centre."""
    from pose_solver import FACE_CHIN, FACE_EYE_LEFT, FACE_EYE_RIGHT, FACE_LEFT, FACE_RIGHT, FACE_TOP
    turn = turn or R.identity()
    w, h = SYNTH_FRAME
    centre = solver.rest_pos[solver.full_idx["head"]] + np.array([0.0, 3.0, 8.0])
    local = {FACE_LEFT: (7.0, 0.0, 0.0), FACE_RIGHT: (-7.0, 0.0, 0.0),
             FACE_EYE_LEFT: (4.5, 7.0, 3.0), FACE_EYE_RIGHT: (-4.5, 7.0, 3.0),
             FACE_TOP: (0.0, 6.0, 11.0), FACE_CHIN: (0.0, 6.0, -11.0)}

    def to_image(p: np.ndarray) -> Landmark:
        lm = comp_to_landmark(p)  # metres in MediaPipe axes; any uniform scale works
        return Landmark(x=lm.x / w * 100.0, y=lm.y / h * 100.0, z=lm.z / w * 100.0)

    pts = [to_image(centre)] * 478
    for i, off in local.items():
        pts[i] = to_image(centre + turn.apply(np.array(off)))
    return pts


def synth_hand(solver: PoseSolver, side: str) -> list[Landmark]:
    """Landmarks at the rig's real joint positions (anatomical placement), NOT
    placed to satisfy the solver's own aim table."""
    hp = solver.finger_rest_pos
    at: dict[int, np.ndarray] = {}
    for lm, joint in HAND_JOINT_AT.items():
        at[int(lm)] = hp[f"{joint}{side}"]
    for lm, last in HAND_TIP_OF.items():
        bone = f"{last}{side}"
        at[int(lm)] = hp[bone] + solver.finger_rest_global[bone].apply(bone_axis(bone)) * FINGER_TIP_LEN_CM[last]
    return [comp_to_landmark(at[i]) for i in range(21)]


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

class Report:
    def __init__(self) -> None:
        self.failures = 0

    def check(self, ok: bool, msg: str) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        self.failures += 0 if ok else 1


def check_rest_identity(solver: PoseSolver, rep: Report) -> None:
    print("\n1a. Rest-pose identity (rig's own bind pose in, bind pose out)")
    pose = synth_pose(solver)
    hands = {s: synth_hand(solver, s) for s in ("_l", "_r")}
    body = solver.solve(pose, None, None, hands["_l"], hands["_r"])
    errs = [quat_angle_deg(b.rotation, BIND_POSES[i]) for i, b in enumerate(body)]
    bad = [f"{BONE_NAMES[i]} {e:.3f}deg" for i, e in enumerate(errs) if e > TOL_DEG]
    rep.check(not bad, f"body: {22 - len(bad)}/22 bones equal BIND_POSES" + (f"  off: {', '.join(bad)}" if bad else ""))

    left, right = solver.solve_hands(pose, hands["_l"], hands["_r"])
    # Compared as GLOBAL orientation, not parent-local: a metacarpal's known aim
    # approximation (below) lands in its child's local rotation while the child still
    # points exactly where it should, and locals would report that as the child's error.
    g_rot, g_pos = fk_body(solver, body)
    got: dict[str, float] = {}
    for side, fb in (("_l", left), ("_r", right)):
        fr, _ = fk_hand(solver, side, g_rot[f"hand{side}"], g_pos[f"hand{side}"], fb)
        for b in fb:
            got[b.name] = math.degrees((solver.finger_rest_global[b.name].inv() * fr[b.name]).magnitude())
    bad = [f"{n} {e:.3f}deg" for n, e in got.items() if "metacarpal" not in n and e > TOL_DEG]
    n_exact = sum(1 for n in got if "metacarpal" not in n)
    rep.check(not bad, f"fingers: {n_exact - len(bad)}/{n_exact} phalanges + thumb bones at rest orientation"
              + (f"  off: {', '.join(bad)}" if bad else ""))
    # Metacarpals are the one disclosed approximation: MediaPipe has no landmark at
    # a metacarpal's base, so they are aimed WRIST->MCP (see pose_solver.py).
    worst = max(e for n, e in got.items() if "metacarpal" in n)
    rep.check(worst < 15.0, f"fingers: metacarpals within 15deg of rest (max {worst:.2f}deg, "
              "known WRIST->MCP approximation)")

    # Wrist roll: rolling the measured hand about the forearm must come back out of
    # the rig, which a swing-only hand aim could not do at all.
    for deg in (45.0, -60.0):
        rolled = PoseSolver()
        axis = np.array([1.0, 0.0, 0.0])
        roll = R.from_rotvec(axis * math.radians(deg))
        centre = rolled.finger_rest_pos["hand_l"]
        rolled_lms = [comp_to_landmark(centre + roll.apply(landmarks_to_comp([lm])[0] - centre))
                      for lm in hands["_l"]]
        out = rolled.solve(pose, None, None, rolled_lms, None)
        g_rot, _ = fk_body(rolled, out)
        got = g_rot["hand_l"] * rolled.rest_global[rolled.full_idx["hand_l"]].inv()
        err = math.degrees((roll.inv() * got).magnitude())
        rep.check(err < TOL_DEG, f"hand_l roll {deg:+.0f}deg about the forearm reproduced ({err:.4f}deg)")

    face_solver = PoseSolver()
    body = face_solver.solve(pose, synth_face(face_solver), SYNTH_FRAME)
    bad = [f"{BONE_NAMES[i]} {e:.3f}deg" for i, b in enumerate(body)
           if (e := quat_angle_deg(b.rotation, BIND_POSES[i])) > TOL_DEG]
    rep.check(not bad, f"body + straight-ahead face mesh: {22 - len(bad)}/22 bones equal BIND_POSES"
              + (f"  off: {', '.join(bad)}" if bad else ""))

    # A turned head must come out as exactly that head orientation after Unreal-style
    # FK (neck_02 held at bind under neck_01), whatever the neck/head split is.
    turn = R.from_euler("zxy", [30.0, -15.0, 10.0], degrees=True)  # yaw, pitch, roll in component axes
    g_rot, _ = fk_body(face_solver, face_solver.solve(pose, synth_face(face_solver, turn), SYNTH_FRAME))
    hi = face_solver.full_idx["head"]
    err = math.degrees((turn.inv() * g_rot["head"] * face_solver.rest_global[hi].inv()).magnitude())
    rep.check(err < TOL_DEG, f"turned face mesh (yaw 30, pitch -15, roll 10) reproduced by head after FK ({err:.4f}deg)")

    print("\n1b. Rest pose at the rig's REAL joint positions (report - measures the landmark mapping)")
    body = solver.solve(synth_pose(solver, anatomical=True))
    errs = {BONE_NAMES[i]: quat_angle_deg(b.rotation, BIND_POSES[i]) for i, b in enumerate(body)}
    off = {k: v for k, v in errs.items() if v > 0.05}
    print("  body locals off bind: " + (", ".join(f"{k} {v:.2f}" for k, v in off.items()) or "none"))
    left, right = solver.solve_hands(synth_pose(solver), synth_hand(solver, "_l"), synth_hand(solver, "_r"))
    g_rot, g_pos = fk_body(solver, solver.solve(synth_pose(solver)))
    for side, fb in (("_l", left), ("_r", right)):
        fr, _ = fk_hand(solver, side, g_rot[f"hand{side}"], g_pos[f"hand{side}"], fb)
        # Global orientation error per bone - locals would smear a parent's error into its child.
        line = ", ".join(f"{n[:-2]} {math.degrees((solver.finger_rest_global[n].inv() * fr[n]).magnitude()):.1f}"
                         for n, *_ in FINGER_CHAIN if n.endswith(side))
        print(f"  finger globals off rest{side} (deg): {line}")


def check_bind_fk(solver: PoseSolver, rep: Report) -> None:
    print("\n2. Bind-pose FK upright and symmetric")
    pos = {n: solver.rest_pos[i] for i, n in enumerate(solver.full_names)}
    z = lambda n: pos[n][2]  # noqa: E731
    rep.check(z("head") > z("foot_l") and z("head") > z("foot_r"), "head above feet")
    rep.check(z("thigh_l") > z("calf_l") > z("foot_l") and z("thigh_r") > z("calf_r") > z("foot_r"),
              "thigh > calf > foot descending, both legs")
    mirror = np.array([-1.0, 1.0, 1.0])
    sym = max(np.linalg.norm(pos[f"{b}_l"] * mirror - pos[f"{b}_r"])
              for b in ("thigh", "calf", "foot", "ball", "upperarm", "lowerarm", "hand"))
    rep.check(sym < 0.05, f"body L/R mirror-symmetric (max {sym:.3f} cm)")
    rep.check(np.allclose(pos["foot_l"], (14.09, -0.99, 8.24), atol=0.01),
              f"foot_l at {np.round(pos['foot_l'], 2).tolist()} == ik_foot_l (14.09, -0.99, 8.24)")
    fsym = max(np.linalg.norm(solver.finger_rest_pos[n] * mirror - solver.finger_rest_pos[n[:-1] + "r"])
               for n, *_ in FINGER_CHAIN if n.endswith("_l"))
    rep.check(fsym < 0.05, f"fingers L/R mirror-symmetric (max {fsym:.3f} cm)")
    below = all(solver.finger_rest_pos[n][2] < z("upperarm_l") for n, *_ in FINGER_CHAIN)
    rep.check(below, "all finger joints below shoulder height (A-pose hands hang)")


def check_calibration(rep: Report) -> None:
    print("\n2b. Timed calibration (synthetic clock, no camera)")
    solver = PoseSolver()
    pose, face = synth_pose(solver), synth_face(solver)
    solver.begin_calibration(countdown_s=3.0, samples=30, now_s=0.0)
    phases: list[str] = []
    for i in range(200):  # ~6.6 s at 30 fps
        phases.append(solver.update_calibration(pose, face, SYNTH_FRAME, now_s=i / 30.0).phase)
    counts = {p: phases.count(p) for p in dict.fromkeys(phases)}
    rep.check(list(counts) == ["countdown", "sampling", "done", "idle"],
              f"phases run countdown -> sampling -> done -> idle {counts}")
    rep.check(counts["countdown"] >= 89, f"countdown lasts ~3 s ({counts['countdown']} frames at 30 fps)")
    rep.check(counts["sampling"] + 1 == 30, f"averaged over 30 frames ({counts['sampling'] + 1})")
    # The rig's own rest pose is upright and looking straight ahead, so a calibration
    # taken on it must be a no-op - anything else means the calibration injects a bias.
    rep.check(abs(solver.torso_lean_offset_deg) < 1e-6,
              f"lean offset on the rig's own rest pose is 0 ({solver.torso_lean_offset_deg:+.4f} deg)")
    rep.check(math.degrees(solver.head_neutral.magnitude()) < 1e-3,
              f"head neutral on a straight-ahead face is identity "
              f"({math.degrees(solver.head_neutral.magnitude()):.4f} deg)")
    body = solver.solve(pose, face, SYNTH_FRAME)
    bad = [BONE_NAMES[i] for i, b in enumerate(body) if quat_angle_deg(b.rotation, BIND_POSES[i]) > TOL_DEG]
    rep.check(not bad, f"rest pose still solves to bind after calibrating ({22 - len(bad)}/22)")


def check_ground_lock(rep: Report) -> None:
    print("\n2d. Ground locking (synthetic)")
    solver = PoseSolver()
    rest = synth_pose(solver)
    floor = solver._rest_ground_z

    def lowest(landmarks: list[Landmark], lock: bool = True) -> tuple[float, float]:
        s = PoseSolver(ground_lock=lock)
        out = s.solve(landmarks)
        _, pos = fk_body(s, out)
        return min(pos[b][2] for b in PoseSolver.GROUND_CONTACT_BONES), out[0].position["z"]

    foot_z, pelvis_z = lowest(rest)
    rep.check(abs(pelvis_z - 95.8968) < 1e-3, f"rest pose keeps the bind pelvis height ({pelvis_z:.4f} cm)")
    rep.check(abs(foot_z - floor) < 1e-6, f"rest pose stands on the rig's own floor ({foot_z:.3f} cm)")

    # A crouch: knees and ankles pulled up towards the hips. Without the lock the
    # character's feet leave the floor by exactly the amount it crouched.
    pts = landmarks_to_comp(rest)
    crouched = list(rest)
    for lm, drop in ((P.LEFT_KNEE, 15.0), (P.RIGHT_KNEE, 15.0), (P.LEFT_ANKLE, 30.0),
                     (P.RIGHT_ANKLE, 30.0), (P.LEFT_FOOT_INDEX, 30.0), (P.RIGHT_FOOT_INDEX, 30.0)):
        p = pts[int(lm)].copy()
        p[2] += drop
        crouched[int(lm)] = comp_to_landmark(p)
    locked_foot, locked_pelvis = lowest(crouched)
    loose_foot, loose_pelvis = lowest(crouched, lock=False)
    rep.check(abs(locked_foot - floor) < 1e-6,
              f"crouching keeps the foot on the floor ({locked_foot:.3f} cm; unlocked it floats to {loose_foot:.1f})")
    rep.check(locked_pelvis < loose_pelvis - 1.0,
              f"and the pelvis drops to do it ({locked_pelvis:.1f} vs a pinned {loose_pelvis:.1f} cm)")
    # Pinned means pinned: without the lock the pelvis is hip_mid + a constant, so a
    # crouch that never moves the hips doesn't move it at all. (Not 95 cm here - these
    # synthetic landmarks carry the rig's absolute positions, where real MediaPipe
    # world landmarks are hip-centred.)
    rep.check(abs(loose_pelvis - lowest(rest, lock=False)[1]) < 1e-6,
              f"ground_lock=False ignores the crouch entirely ({loose_pelvis:.1f} cm either way)")


def check_occlusion_gating(rep: Report) -> None:
    print("\n2c. Occlusion gating (synthetic)")
    from pose_solver import HOLD_BLEND_FRAMES

    solver = PoseSolver()
    rest = synth_pose(solver)

    def bent(confidence: float) -> list[Landmark]:
        """The rest pose with the left knee thrown 40 deg forward - what an invented
        landmark looks like - at the given confidence."""
        pts = [Landmark(lm.x, lm.y, lm.z, confidence, confidence) for lm in rest]
        knee = landmarks_to_comp(rest)[int(P.LEFT_KNEE)]
        hip = landmarks_to_comp(rest)[int(P.LEFT_HIP)]
        moved = hip + R.from_euler("x", 40, degrees=True).apply(knee - hip)
        lm = comp_to_landmark(moved)
        pts[int(P.LEFT_KNEE)] = Landmark(lm.x, lm.y, lm.z, confidence, confidence)
        return pts

    def thigh_angle(landmarks: list[Landmark], with_hands: bool = False) -> float:
        out = solver.solve(landmarks)
        if with_hands:
            solver.solve_hands(landmarks, [], [])  # conductor.py's per-frame call pattern
        _, g_pos = fk_body(solver, out)
        rest_dir = solver.rest_pos[solver.full_idx["calf_l"]] - solver.rest_pos[solver.full_idx["thigh_l"]]
        return angle_deg(g_pos["calf_l"] - g_pos["thigh_l"], rest_dir)

    for _ in range(5):
        thigh_angle(rest)  # confident: establishes the pose to hold
    moved_confident = thigh_angle(bent(1.0))
    rep.check(moved_confident > 35.0, f"confident landmarks are followed ({moved_confident:.1f} deg of 40)")

    solver = PoseSolver()
    for _ in range(5):
        thigh_angle(rest)
    held = [thigh_angle(bent(0.2)) for _ in range(HOLD_BLEND_FRAMES * 2)]
    rep.check(held[-1] < 1.0, f"low-confidence landmarks are held, not followed "
              f"(settles at {held[-1]:.2f} deg)")
    rep.check(max(held) < 1.0, f"the invented pose is never shown, not even for one frame "
              f"(worst {max(held):.2f} deg)")

    back = [thigh_angle(bent(1.0)) for _ in range(HOLD_BLEND_FRAMES + 2)]
    rep.check(back[-1] > 35.0, f"following resumes when confidence returns ({back[-1]:.1f} deg)")
    rep.check(all(b - a > -1e-9 for a, b in zip(back, back[1:])),
              "and eases back monotonically rather than snapping")

    # Hysteresis: between the two thresholds, a held bone stays held.
    solver = PoseSolver()
    for _ in range(5):
        thigh_angle(rest)
    for _ in range(HOLD_BLEND_FRAMES * 2):
        thigh_angle(bent(0.2))
    between = thigh_angle(bent(0.55))  # above HOLD_BELOW, below RESUME_ABOVE
    rep.check(between < 1.0, f"a held bone stays held between the thresholds ({between:.2f} deg)")

    # conductor.py calls solve() and then solve_hands() on every frame, and both run
    # the body solve. The hold has to advance once per FRAME, not once per call - the
    # checks above only ever call solve(), so they can't see it stepping twice.
    curves: list[list[float]] = []
    for with_hands in (False, True):
        solver = PoseSolver()
        for _ in range(5):
            thigh_angle(rest, with_hands)
        for _ in range(HOLD_BLEND_FRAMES * 2):
            thigh_angle(bent(0.2), with_hands)
        curves.append([thigh_angle(bent(1.0), with_hands) for _ in range(HOLD_BLEND_FRAMES + 2)])
    apart = max(abs(a - b) for a, b in zip(*curves))
    rep.check(apart < TOL_DEG, f"solve_hands() after solve() doesn't step the hold a second time "
              f"(ease-out {apart:.3f} deg apart from solve() alone)")


# What a MetaHuman does with the Live Link Face head curves, as MEASURED on UE 5.8 by
# tests/ue_head_probe.py --measure. Written out here, not imported from
# live_link.face: checking the conversion against its own constants would
# pass by construction, the same way the thumb bug survived its own aim table.
# Rotation in component space (X = character's left, Y = forward, Z = up), absolute:
#   headYaw +1 -> -50 deg about Z, headPitch +1 -> +50 deg about X,
#   headRoll +1 -> -50 deg about Y, composed pitch * roll * yaw.
def wire_head_curves(packet: bytes) -> tuple[float, float, float]:
    """headYaw, headPitch, headRoll as they sit on the wire (slots 52-54)."""
    name_len = struct.unpack("!i", packet[41:45])[0]
    return struct.unpack("!61f", packet[45 + name_len + 17:])[52:55]


def metahuman_head_from_packet(packet: bytes) -> R:
    yaw, pitch, roll = wire_head_curves(packet)
    return (R.from_rotvec([50.0 * pitch, 0.0, 0.0], degrees=True)
            * R.from_rotvec([0.0, -50.0 * roll, 0.0], degrees=True)
            * R.from_rotvec([0.0, 0.0, -50.0 * yaw], degrees=True))


def _face_packet(solver: PoseSolver) -> bytes:
    """The face channel exactly as conductor sends it: solver -> curves -> wire."""
    return LiveLinkFaceEncoder(name=LIVE_TRACKING.face).encode(head_rotation_to_curves(solver.head_rotation))


def _turn_whole_body(landmarks: list[Landmark], turn: R) -> list[Landmark]:
    pts = landmarks_to_comp(landmarks)
    hip_mid = (pts[int(P.LEFT_HIP)] + pts[int(P.RIGHT_HIP)]) * 0.5
    return [comp_to_landmark(hip_mid + turn.apply(p - hip_mid)) for p in pts]


def check_face_channel_head(rep: Report) -> None:
    print("\n2e. Face-channel head round-trip (synthetic, through the wire)")
    # Turned torsos matter most: the curve path is absolute, so a torso-relative
    # passthrough bug is invisible square-on and only shows once the body turns.
    torsos = {"square": R.identity(),
              "yaw +45": R.from_euler("z", 45, degrees=True),
              "yaw -60": R.from_euler("z", -60, degrees=True),
              "yaw 30 + lean 10": R.from_euler("zx", [30, -10], degrees=True),
              "yaw -20 + roll 8": R.from_euler("zy", [-20, 8], degrees=True)}
    heads = {"straight": R.identity(),
             "yaw 30": R.from_euler("z", 30, degrees=True),
             "pitch -15": R.from_euler("x", -15, degrees=True),
             "roll 10": R.from_euler("y", 10, degrees=True),
             "yaw 35 pitch 20 roll -12": R.from_euler("zxy", [35, 20, -12], degrees=True)}
    worst, worst_case, passthrough = 0.0, "", 0.0
    for tname, torso in torsos.items():
        for hname, head in heads.items():
            solver = PoseSolver()
            pose = _turn_whole_body(synth_pose(solver), torso)
            solver.solve(pose, synth_face(solver, torso * head), SYNTH_FRAME)
            got = metahuman_head_from_packet(_face_packet(solver))
            err = math.degrees((got.inv() * (torso * head)).magnitude())
            if err > worst:
                worst, worst_case = err, f"{tname} / {hname}"
            # What sending the torso-relative head alone would have shown instead.
            passthrough = max(passthrough, math.degrees((head.inv() * (torso * head)).magnitude()))
    rep.check(worst < 0.01, f"MetaHuman head lands on the performer's head, {len(torsos) * len(heads)} "
              f"torso/head combinations (worst {worst:.4f} deg{', ' + worst_case if worst_case else ''}; "
              f"a torso-relative passthrough would be off by up to {passthrough:.1f})")

    # Calibrated neutral means the same in both paths: the head in line with the
    # torso. Calibrate on a torso turned 20 deg with the face mesh pitched 8 deg off
    # it (the mesh's own forehead->chin offset) - afterwards that pose must put the
    # MetaHuman head in line with the torso the body stream RENDERS, not at identity.
    # Compared against the rendered torso rather than the synthetic one on purpose:
    # measure_torso_lean_deg() reads lean along the camera's forward axis, so a torso
    # turned at calibration under-counts the rig's 5.8 deg rest lean (0.35 deg at 20,
    # 1.7 at 45). That is a lean-calibration issue the head correctly follows.
    solver = PoseSolver()
    torso = R.from_euler("z", 20, degrees=True)
    pose = _turn_whole_body(synth_pose(solver), torso)
    face = synth_face(solver, torso * R.from_euler("x", 8, degrees=True))
    solver.begin_calibration(countdown_s=0.0, samples=30, now_s=0.0)
    for i in range(31):
        solver.update_calibration(pose, face, SYNTH_FRAME, now_s=i / 30.0)
    g_rot, _ = fk_body(solver, solver.solve(pose, face, SYNTH_FRAME))
    rendered = g_rot["spine_04"] * solver.rest_global[solver.full_idx["spine_04"]].inv()
    err = math.degrees((metahuman_head_from_packet(_face_packet(solver)).inv() * rendered).magnitude())
    rep.check(err < 0.01, f"after calibration the neutral head sits in line with the rendered torso ({err:.4f} deg)")


def check_face_channel_moves(recs: list[Path], rep: Report) -> None:
    """The old failure was silent: the three head channels read zero for the whole
    project while everything else worked. So: on real captures, through the wire,
    the head channels must actually move."""
    print("\n2f. Face-channel head moves on real captures (not-zero regression)")
    if not recs:
        print("  SKIPPED (no recordings)")
        return
    for path in recs:
        rec, _ = load_trimmed(path)
        frame_size = tuple(int(v) for v in rec["frame_size"])
        solver = PoseSolver()
        curves = []
        for f in range(len(rec["t_ms"])):
            if not rec["pose_valid"][f]:
                continue
            face = to_landmarks(rec["face_image"][f]) if rec["face_valid"][f] else None
            solver.solve(to_landmarks(rec["pose_world"][f]), face, frame_size)
            curves.append(wire_head_curves(_face_packet(solver)))
        spread = np.ptp(np.array(curves), axis=0) * 50.0  # degrees, at the measured 50/unit
        rep.check(bool(np.all(spread > 1.0)),
                  f"{path.name}: head curves span yaw {spread[0]:.1f}, pitch {spread[1]:.1f}, "
                  f"roll {spread[2]:.1f} deg over {len(curves)} frames (each must exceed 1 deg)")


# ---- root translation -----------------------------------------------------------

def _project(world: list[Landmark], cam_t: np.ndarray, fov_deg: float,
             frame: tuple[int, int], confidence: float = 1.0) -> list[Landmark]:
    """Pretend camera: take the 3D landmarks, shift them by cam_t (where the hips are,
    seen from the camera, metres) and project them into pixels, then back to 0..1
    image coordinates like MediaPipe's image landmarks.

    Written out here on purpose rather than reusing the solver's camera_matrix(): if
    the solver got the pinhole maths wrong, using its own matrix would hide that."""
    w, h = frame
    f = (w / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    out = []
    for lm in world:
        x, y, z = lm.x + cam_t[0], lm.y + cam_t[1], lm.z + cam_t[2]
        u, v = f * x / z + w / 2.0, f * y / z + h / 2.0
        out.append(Landmark(u / w, v / h, 0.0, confidence, confidence))
    return out


def _pelvis(bones: list) -> np.ndarray:
    p = bones[0].position
    return np.array([p["x"], p["y"], p["z"]])


def check_root_translation(rep: Report) -> None:
    """Synthetic: a known body at a known spot in front of a known camera. The
    expected answers come from the conventions alone (CLAUDE.md: component X = the
    character's left, Y = forward; MediaPipe's +x = the performer's left = the
    picture's right), not from the solver's own mapping."""
    print("\n2g. Root translation (synthetic camera)")
    world = synth_pose(PoseSolver())
    fov = 80.0
    start = np.array([0.0, 0.0, 2.5])  # hips 2.5 m in front of the lens

    def run(solver: PoseSolver, cam_t: np.ndarray, confidence: float = 1.0) -> np.ndarray:
        img = _project(world, cam_t, fov, SYNTH_FRAME, confidence)
        return _pelvis(solver.solve(world, None, SYNTH_FRAME, image_landmarks=img))

    # Off means off: no image landmarks, or the switch off, gives exactly the old output.
    old = PoseSolver().solve(world, None, SYNTH_FRAME)
    img = _project(world, start, fov, SYNTH_FRAME)
    rep.check(PoseSolver().solve(world, None, SYNTH_FRAME, image_landmarks=None) == old,
              "without image landmarks the output is identical to before")
    rep.check(PoseSolver(root_translation=False).solve(world, None, SYNTH_FRAME, image_landmarks=img) == old,
              "with root_translation=False the output is identical to before")

    solver = PoseSolver()
    solver.camera_fov_deg = fov
    home = run(solver, start)  # first frame = the origin
    rep.check(np.allclose(home, _pelvis(old), atol=1e-6),
              f"the first frame is the origin: pelvis unchanged ({home - _pelvis(old)} cm)")

    # The PnP itself: does the solver find the spot the pretend camera was given?
    t = solver._camera_translation(world, _project(world, start + [0.3, -0.1, 0.4], fov, SYNTH_FRAME), SYNTH_FRAME)
    err = float(np.linalg.norm(t - (start + [0.3, -0.1, 0.4])) * 100.0)
    rep.check(err < 0.01, f"solvePnP recovers the camera-space position ({err:.5f} cm)")

    # Directions. Small steps (under the 20 cm step limit) so the limit plays no part.
    left = run(solver, start + [0.15, 0.0, 0.0]) - home    # picture's right = performer's left
    rep.check(abs(left[0] - 15.0) < 0.01 and abs(left[1]) < 0.01,
              f"15 cm to the performer's left -> +15 cm X ({left[0]:+.3f}, {left[1]:+.3f})")
    run(solver, start)  # back to the origin first, so this step stays under the step limit
    closer = run(solver, start + [0.0, 0.0, -0.15]) - home  # toward the camera
    rep.check(abs(closer[1] - 15.0) < 0.01 and abs(closer[0]) < 0.01,
              f"15 cm toward the camera -> +15 cm Y ({closer[0]:+.3f}, {closer[1]:+.3f})")
    rep.check(abs(closer[2]) < 1e-6, f"height untouched, it stays with ground lock ({closer[2]:+.6f} cm)")

    # Gain scales the offset, live.
    solver.root_gain = 2.0
    doubled = run(solver, start + [0.0, 0.0, -0.15]) - home
    solver.root_gain = 1.0
    rep.check(abs(doubled[1] - 30.0) < 0.01, f"gain 2 doubles the offset ({doubled[1]:.3f} cm)")

    # Lost hips: no confident points -> the character stays where it was last seen.
    run(solver, start + [0.1, 0.0, 0.0])
    frozen = run(solver, start + [1.0, 0.0, 0.0], confidence=0.0) - home
    rep.check(abs(frozen[0] - 10.0) < 0.01, f"hips lost -> position frozen ({frozen[0]:.3f} cm, last seen 10)")

    # Step limit: a 2 m jump in one frame moves only ROOT_MAX_STEP_CM.
    before = run(solver, start + [0.1, 0.0, 0.0])
    jumped = run(solver, start + [2.1, 0.0, 0.0])
    rep.check(abs(jumped[0] - before[0] - ROOT_MAX_STEP_CM) < 0.01,
              f"a one-frame 2 m jump moves only {jumped[0] - before[0]:.2f} cm (limit {ROOT_MAX_STEP_CM})")

    # Re-centre: where you stand next becomes the centre; the character walks back to it.
    solver.recentre_root()
    for _ in range(30):
        back = run(solver, start + [2.1, 0.0, 0.0]) - home
    rep.check(np.allclose(back[:2], 0.0, atol=0.01), f"re-centre brings the character back to the centre "
                                                     f"({back[0]:+.3f}, {back[1]:+.3f})")

    # Ground lock as a live switch on the same solver: switched off, the height must be
    # what a solver built with ground_lock=False gives; back on, the locked height again.
    # (Not simply 95 cm: this synthetic body sits at the rig's real height instead of
    # being hip-centred like MediaPipe's, and the unlocked height includes that.)
    unlocked_ref = _pelvis(PoseSolver(ground_lock=False).solve(world, None, SYNTH_FRAME))[2]
    solver.ground_lock = False
    loose = run(solver, start + [2.1, 0.0, 0.0])
    solver.ground_lock = True
    locked = run(solver, start + [2.1, 0.0, 0.0])
    rep.check(abs(loose[2] - unlocked_ref) < 1e-6 and abs(locked[2] - home[2]) < 1e-6,
              f"ground lock switches live (off {loose[2]:.3f} = unlocked height, on {locked[2]:.3f})")

    # Calibration sets the origin (averaged) and the stride scale. On the rig's own
    # body the performer's hips are exactly Manny's height, so the scale must be 1.
    cal = PoseSolver()
    cal.camera_fov_deg = fov
    cal.begin_calibration(countdown_s=0.0, samples=5, now_s=0.0)
    for i in range(5):
        cal.update_calibration(world, None, SYNTH_FRAME, now_s=1.0 + i,
                               image_landmarks=_project(world, start + [0.5, 0.0, 0.0], fov, SYNTH_FRAME))
    rep.check(abs(cal.root_stride_scale - 1.0) < 1e-6,
              f"calibrating on Manny's own proportions gives stride scale 1 ({cal.root_stride_scale:.6f})")
    at_origin = _pelvis(cal.solve(world, None, SYNTH_FRAME,
                                  image_landmarks=_project(world, start + [0.5, 0.0, 0.0], fov, SYNTH_FRAME)))
    rep.check(np.allclose(at_origin, _pelvis(old), atol=0.01),
              f"after calibrating, the calibration spot is the centre ({at_origin - _pelvis(old)})")


def check_root_translation_captures(recs: list[Path], rep: Report) -> None:
    """On real captures: standing still must not wander, and the walk up to the
    laptop at the end of each clip must read as coming closer."""
    print("\n2h. Root translation on real captures")
    if not recs:
        print("  SKIPPED (no recordings)")
        return
    for path in recs:
        rec = load_recording(path)
        trims_file = path.parent / "trims.json"
        trim = json.loads(trims_file.read_text()).get(path.name) if trims_file.exists() else None
        frame_size = tuple(int(v) for v in rec["frame_size"])
        solver = PoseSolver()
        rows = []
        for f in range(len(rec["t_ms"])):
            if not rec["pose_valid"][f]:
                continue
            bones = solver.solve(to_landmarks(rec["pose_world"][f]), None, frame_size,
                                 image_landmarks=to_landmarks(rec["pose_image"][f]))
            rows.append((float(rec["t_ms"][f]), *_pelvis(bones)))
        a = np.array(rows)
        if trim is None:
            print(f"  {path.name}: no trim window, skipped")
            continue
        win = a[(a[:, 0] >= trim["start_ms"]) & (a[:, 0] <= trim["end_ms"])]
        sx, sy = float(win[:, 1].std()), float(win[:, 2].std())
        # Measured 2026-10-15: rest.npz 0.22 / 1.16 cm, motion.npz 1.85 / 7.43 cm (that
        # clip moves a lot, which is also why its depth wanders more - the pose bias
        # in UnityMediaPipePose_Findings.md §7.2). Only the standing clip is asserted.
        if path.name == "rest.npz":
            rep.check(sx < 0.5 and sy < 2.0, f"{path.name}: standing still, the root wanders "
                                             f"{sx:.2f} cm sideways, {sy:.2f} cm in depth (std; limits 0.5 / 2)")
        else:
            print(f"  {path.name}: root spread {sx:.2f} cm sideways, {sy:.2f} cm in depth (std, report)")
        walk = a[a[:, 0] > trim["end_ms"]]
        if len(walk) > 10:
            gain = float(walk[-1, 2] - walk[0, 2])
            rep.check(gain > 30.0, f"{path.name}: the walk up to the laptop reads as coming closer "
                                   f"(+{gain:.1f} cm Y over {len(walk)} frames; must exceed 30)")


def _stats(errs: list[float]) -> str:
    a = np.array([e for e in errs if not math.isnan(e)])
    if not a.size:
        return "      n/a"
    return f"{math.sqrt(float(np.mean(a ** 2))):6.2f} {float(np.max(a)):7.2f} {a.size:6d}"


def load_trimmed(path: Path) -> tuple[dict, dict | None]:
    """A recording, cut to its recordings/trims.json window: the walk to and from
    the laptop at either end is in every clip and is not performance."""
    rec = load_recording(path)
    trims_file = path.parent / "trims.json"
    trim = json.loads(trims_file.read_text()).get(path.name) if trims_file.exists() else None
    if trim:
        keep = (rec["t_ms"] >= trim["start_ms"]) & (rec["t_ms"] <= trim["end_ms"])
        rec = {k: (v[keep] if v.ndim and len(v) == len(keep) else v) for k, v in rec.items()}
    return rec, trim


def check_capture(path: Path) -> dict[str, list[float]]:
    print(f"\n3. Absolute direction error - {path.name}")
    # Fresh solver per recording: the head pose is held across face dropouts, and
    # must not leak from one recording into the next.
    solver = PoseSolver()  # torso_lean_offset 0: the torso row then measures the raw solve
    rec, trim = load_trimmed(path)
    frame_size = tuple(int(v) for v in rec["frame_size"])
    if trim:
        print(f"  trimmed to {trim['start_ms']}-{trim['end_ms']} ms (recordings/trims.json)")
    errs: dict[str, list[float]] = {}
    held: dict[str, int] = {}
    add = lambda k, v: errs.setdefault(k, []).append(v)  # noqa: E731
    palm_local = {s: rest_palm_normal_local(solver, s) for s in ("_l", "_r")}
    fwd_local = solver.rest_global[solver.full_idx["head"]].inv().apply(np.array([0.0, 1.0, 0.0]))

    n = len(rec["t_ms"])
    for f in range(n):
        if not rec["pose_valid"][f]:
            continue
        pose = to_landmarks(rec["pose_world"][f])
        face = to_landmarks(rec["face_image"][f]) if rec["face_valid"][f] else None
        lh = to_landmarks(rec["lhand_world"][f]) if rec["lhand_valid"][f] else None
        rh = to_landmarks(rec["rhand_world"][f]) if rec["rhand_valid"][f] else None
        body = solver.solve(pose, face, frame_size, lh, rh)
        g_rot, g_pos = fk_body(solver, body)
        m = landmarks_to_comp(pose)

        # A gated bone is deliberately NOT following the landmarks (they are invented
        # while it is occluded), so its error against them is meaningless. Count the
        # frames instead, and measure direction error only over trusted ones.
        for bone in list(BODY_CHILD) + ["hand_l", "hand_r", "clavicle_l", "clavicle_r"]:
            held[bone] = held.get(bone, 0) + int(solver._hold_weight.get(bone, 0.0) > 0.0)
        for bone, a, b in BODY_TRUTH:
            # Weight, not the gate flag: a bone easing back out of a hold is still
            # partly held, and counting it as live would report the blend as error.
            if solver._hold_weight.get(bone, 0.0) > 0.0:
                continue
            add(bone, angle_deg(g_pos[BODY_CHILD[bone]] - g_pos[bone], m[b] - m[a]))
        for side, wrist, index in (("_l", P.LEFT_WRIST, P.LEFT_INDEX), ("_r", P.RIGHT_WRIST, P.RIGHT_INDEX)):
            add(f"hand{side}", angle_deg(g_rot[f"hand{side}"].apply(bone_axis(f"hand{side}")), m[index] - m[wrist]))
        sh_rig = (g_pos["upperarm_l"] + g_pos["upperarm_r"]) * 0.5
        hip_rig = (g_pos["thigh_l"] + g_pos["thigh_r"]) * 0.5
        sh_m = (m[P.LEFT_SHOULDER] + m[P.RIGHT_SHOULDER]) * 0.5
        hip_m = (m[P.LEFT_HIP] + m[P.RIGHT_HIP]) * 0.5
        add("torso", angle_deg(sh_rig - hip_rig, sh_m - hip_m))
        add("clavicle_l", angle_deg(g_pos["upperarm_l"] - sh_rig, m[P.LEFT_SHOULDER] - sh_m))
        add("clavicle_r", angle_deg(g_pos["upperarm_r"] - sh_rig, m[P.RIGHT_SHOULDER] - sh_m))

        # Head yaw only: the ear->nose vector has an unknown constant pitch offset
        # against the rig's head axis, but its heading is unambiguous.
        head_fwd = g_rot["head"].apply(fwd_local)
        face_fwd = m[P.NOSE] - (m[P.LEFT_EAR] + m[P.RIGHT_EAR]) * 0.5
        flat = np.array([1.0, 1.0, 0.0])
        add("head_yaw", angle_deg(head_fwd * flat, face_fwd * flat))
        head_delta = g_rot["head"] * solver.rest_global[solver.full_idx["head"]].inv()
        if face:
            # Plumbing: after Unreal-style FK (neck_02 at bind under neck_01) the head
            # must point exactly where the face mesh says. Same source, so this checks
            # the neck split / parenting, not the mesh's accuracy.
            mesh = solver._face_mesh_rotation(face, frame_size)
            add("head_vs_mesh", math.degrees((mesh.inv() * head_delta).magnitude()))
        # How far the head turns relative to the torso - a range, not an error.
        torso_delta = g_rot["spine_04"] * solver.rest_global[solver.full_idx["spine_04"]].inv()
        rel_fwd = (torso_delta.inv() * head_delta).apply(np.array([0.0, 1.0, 0.0]))
        add("head_rel_yaw", math.degrees(math.atan2(rel_fwd[0], rel_fwd[1])))
        add("head_rel_pitch", math.degrees(math.asin(float(np.clip(rel_fwd[2], -1.0, 1.0)))))

        hands = {"_l": lh, "_r": rh}
        left, right = solver.solve_hands(pose, lh or [], rh or [])
        for side, fb in (("_l", left), ("_r", right)):
            if hands[side] is None:
                continue
            hm = landmarks_to_comp(hands[side])
            fr, fp = fk_hand(solver, side, g_rot[f"hand{side}"], g_pos[f"hand{side}"], fb)
            for bone, (a, b) in FINGER_TRUTH.items():
                name = f"{bone}{side}"
                child = {"_01": "_02", "_02": "_03"}.get(bone[-3:])
                rig_dir = (fp[name[:-5] + child + side] - fp[name]) if child else fr[name].apply(bone_axis(name))
                add(f"finger:{bone}", angle_deg(rig_dir, hm[int(b)] - hm[int(a)]))
            n_meas = np.cross(hm[int(H.INDEX_FINGER_MCP)] - hm[int(H.WRIST)], hm[int(H.PINKY_MCP)] - hm[int(H.WRIST)])
            add(f"palm_normal{side}", angle_deg(g_rot[f"hand{side}"].apply(palm_local[side]), n_meas))
            # How far the two MODELS disagree about the same joint. The hand_l/hand_r
            # rows above are measured against the pose model's INDEX point, so they
            # can never be smaller than this - it is the floor on that comparison,
            # not solver error.
            pose_index = P.LEFT_INDEX if side == "_l" else P.RIGHT_INDEX
            pose_wrist = P.LEFT_WRIST if side == "_l" else P.RIGHT_WRIST
            add("pose_vs_hand_model", angle_deg(m[pose_index] - m[pose_wrist],
                                                hm[int(H.INDEX_FINGER_MCP)] - hm[int(H.WRIST)]))

    body_keys = [b for b, *_ in BODY_TRUTH] + ["hand_l", "hand_r", "clavicle_l", "clavicle_r", "torso"]
    print(f"  {sum(rec['pose_valid'])}/{n} frames with pose, "
          f"{sum(rec['lhand_valid'])} L-hand, {sum(rec['rhand_valid'])} R-hand")
    n_pose = int(sum(rec["pose_valid"]))
    print(f"  {'bone':<22}{'RMS':>6} {'max':>7} {'frames':>6}  {'held':>5}")
    for k in body_keys:
        pct = f"{held.get(k, 0) / n_pose * 100:4.0f}%" if n_pose else "    -"
        print(f"  {k:<22}{_stats(errs.get(k, []))}  {pct}")
    body_all = [e for k in body_keys for e in errs.get(k, [])]
    print(f"  {'BODY overall':<22}{_stats(body_all)}")
    print(f"  {'(pose vs hand model)':<22}{_stats(errs.get('pose_vs_hand_model', []))}   "
          f"floor on the hand_l/hand_r rows")
    print(f"  {'head_yaw vs pose pts':<22}{_stats(errs.get('head_yaw', []))}   (pose ear->nose; under-reads turns)")
    print(f"  {'head_vs_mesh':<22}{_stats(errs.get('head_vs_mesh', []))}")
    for k in ("head_rel_yaw", "head_rel_pitch"):
        a = np.array(errs[k])
        print(f"  {k:<22}p5 {np.percentile(a, 5):6.1f}  p95 {np.percentile(a, 95):6.1f}  (range vs torso)")
    for k in sorted(k for k in errs if k.startswith("finger:")):
        print(f"  {k:<22}{_stats(errs[k])}")
    fing_all = [e for k in errs if k.startswith("finger:") for e in errs[k]]
    print(f"  {'FINGERS overall':<22}{_stats(fing_all)}")
    for k in ("palm_normal_l", "palm_normal_r"):
        print(f"  {k:<22}{_stats(errs.get(k, []))}")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", nargs="*", type=Path)
    args = ap.parse_args()

    solver = PoseSolver()
    rep = Report()
    check_rest_identity(solver, rep)
    check_bind_fk(solver, rep)
    check_calibration(rep)
    check_ground_lock(rep)
    check_occlusion_gating(rep)
    check_face_channel_head(rep)
    check_root_translation(rep)

    recs = args.recordings or sorted((ROOT / "recordings").glob("*.npz"))
    check_face_channel_moves(recs, rep)
    check_root_translation_captures(recs, rep)
    if not recs:
        print("\n3. Absolute direction error - SKIPPED (no recordings; pass a .npz or add recordings/*.npz)")
    for path in recs:
        check_capture(path)

    print(f"\n{'ALL PASS' if not rep.failures else f'{rep.failures} FAILURE(S)'} (checks 1-2; check 3 is a report)")
    return 1 if rep.failures else 0


if __name__ == "__main__":
    sys.exit(main())
