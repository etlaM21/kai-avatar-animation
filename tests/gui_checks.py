"""
Offline checks for gui.py's two lanes - no camera, no Unreal, no Spark, no window.

    .\\venv\\Scripts\\python.exe tests\\gui_checks.py      (from the module root)

Both lanes run and send at the same time (2026-10-16): same ports (OSC 9001, Live Link
Face 11111), each to its own Live Link subjects, and each can be muted from the GUI's
status report without being stopped. Nothing else would notice if a later change broke
that - Unreal would just show a frozen or flickering character. These checks drive the
real Conductor send path (with a fake camera), the real ProceduralLane, LoopPlayer and
GenerationWorker, against stand-ins and real UDP sockets that record every packet:

1. Side by side: the webcam lane and the player send at the same time; starting or
   stopping one does not stop the other; the player's last packet is present=0.
2. Webcam lane, mute (real Conductor, real UDP): Kai_LiveTracking / _Face while
   sending; Stop sending -> exactly one present=0 packet with the last pose sent, then
   silence, the face included (Unreal holds the last expression); Resume -> present=1
   again. Camera stop (send_tracking_hold): one present=0 unless already holding, and
   the pose socket is closed.
3. Procedural lane, mute: one present=0 with the last pose sent, then silence while
   the clip plays on; Resume -> present=1; a restarted player inherits the mute; Stop
   playback while muted sends nothing more.
4. A generation in flight across Stop playback finishes into the cache but is never
   played; a request still waiting behind it is cancelled; later it is a cache hit.
5. Queue editing (LoopPlayer.clear_pending via ProceduralLane.rearrange) and a player
   restart that carries the current and queued clips across, in order.
6. Generation-time text, stay in place.

Exit code 1 on any failure.
"""
from __future__ import annotations

import queue
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

MODULE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_ROOT))

import gui  # noqa: E402  (puts mirroring/ on sys.path too)
from gui import (  # noqa: E402
    CANCELLED, FAILED, GENERATING, READY, WAITING, GenerationWorker, Item, ProceduralLane,
    generation_time_text, held_in_place, send_tracking_hold,
)
sys.path.insert(0, str(MODULE_ROOT / "mirroring" / "tests"))
import conductor as conductor_module  # noqa: E402
from mediapipe_holistic_capture import FaceFrame, HandsFrame  # noqa: E402
from mediapipe_pose_capture import PoseFrame  # noqa: E402
from pose_solver import PoseSolver  # noqa: E402
from procedural_animation.procedural_conductor import Lane  # noqa: E402
from procedural_animation.retarget import STREAMED_BONES, Retargeter  # noqa: E402
from procedural_animation.source_skeletons import load_soma77  # noqa: E402
from remote_kimodo_service.clip_cache import ClipCache  # noqa: E402
from remote_kimodo_service.fake_kimodo_server import FakeKimodo  # noqa: E402
from remote_kimodo_service.kimodo_client import KimodoClient  # noqa: E402
from remote_kimodo_service.kimodo_contract import GenerationRequest  # noqa: E402
from remote_kimodo_service.player import LoopPlayer, Sender  # noqa: E402
from solver_checks import synth_pose  # noqa: E402

REAL_FIXTURE = MODULE_ROOT / "procedural_animation" / "tests" / "fixtures" / "kimodo_real_turn_around_2s.npz"


class Report:
    def __init__(self) -> None:
        self.failures = 0

    def check(self, ok: bool, msg: str) -> None:
        print(f"  {'PASS' if ok else 'FAIL'}  {msg}")
        if not ok:
            self.failures += 1


# ---- stand-ins ------------------------------------------------------------------

class FakePipeline:
    """The webcam lane as a thread: while running it appends a present=1 'tracking'
    packet to the shared log every 5 ms, and a present=0 one when it stops (what
    PipelineController.stop -> send_tracking_hold does)."""

    def __init__(self, log: list) -> None:
        self.log = log
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        self._stop.clear()

        def run() -> None:
            while not self._stop.is_set():
                self.log.append(("tracking", 1.0, time.perf_counter()))
                time.sleep(0.005)
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(0.5)
        self.log.append(("tracking", 0.0, time.perf_counter()))


class _OscLog:
    """Stands in for SimpleUDPClient inside a real Sender."""
    def __init__(self, log: list) -> None:
        self.log = log

    def send_message(self, address: str, args: list) -> None:
        self.log.append(("prompt", float(args[0]), time.perf_counter(), address, list(args)))


def make_player_factory(log: list, created: list):
    def make() -> LoopPlayer:
        sender = Sender(face=False)
        sender.pose.client = _OscLog(log)
        player = LoopPlayer(sender)
        created.append(player)
        return player
    return make


def presents(log: list, tag: str) -> list[float]:
    return [entry[1] for entry in list(log) if entry[0] == tag]


# ---- 1 ---------------------------------------------------------------------------

def check_side_by_side(motion, rep: Report) -> None:
    print("\n1. Both lanes send at the same time")
    log: list = []
    created: list = []
    pipeline = FakePipeline(log)
    lanes = ProceduralLane(make_player_factory(log, created))
    pipeline.start()
    err = lanes.start()
    rep.check(err is None and lanes.player is not None, f"the player starts while the webcam lane runs ({err or 'ok'})")
    rep.check(lanes.deliver(lanes.epoch, motion, "A"), "a clip of the current session reaches the player")
    time.sleep(0.3)
    t_mid = time.perf_counter()
    window = [e for e in list(log) if t_mid - 0.2 <= e[2] <= t_mid]
    both = {e[0] for e in window}
    rep.check(both == {"tracking", "prompt"},
              f"in the same 0.2 s both lanes sent ({sum(e[0] == 'tracking' for e in window)} webcam, "
              f"{sum(e[0] == 'prompt' for e in window)} player packets)")
    pipeline.stop()
    n = len(presents(log, "prompt"))
    time.sleep(0.15)
    rep.check(len(presents(log, "prompt")) > n, "stopping the webcam lane leaves the player sending")
    lanes.shutdown()
    p = presents(log, "prompt")
    rep.check(p[-1] == 0.0 and all(v == 1.0 for v in p[:-1]),
              f"the player sent present=1 while playing ({len(p) - 1} packets), then present=0 on stop")
    rep.check(len(created) == 1 and not created[0]._thread.is_alive(), "the player thread has ended")


# ---- 2 ---------------------------------------------------------------------------

class _FakeCap:
    """The camera Conductor opens: only its size is read outside run()."""
    def get(self, prop) -> float:
        return {3: 1920.0, 4: 1080.0}.get(int(prop), 0.0)   # CAP_PROP_FRAME_WIDTH / HEIGHT

    def release(self) -> None:
        pass


def _udp_listener() -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    s.settimeout(0.3)
    return s


def _drain(sock: socket.socket) -> list[bytes]:
    out = []
    while True:
        try:
            out.append(sock.recv(65536))
        except socket.timeout:
            return out


def check_tracking_mute(rep: Report) -> None:
    print("\n2. Webcam lane: Stop / Resume sending, camera stop (real Conductor, real UDP)")
    from pythonosc.osc_message import OscMessage

    pose_rx, face_rx = _udp_listener(), _udp_listener()
    real_open = conductor_module.open_camera
    conductor_module.open_camera = lambda *_a, **_k: _FakeCap()
    try:
        c = conductor_module.Conductor(None, pose_port=pose_rx.getsockname()[1],
                                       face_port=face_rx.getsockname()[1], root_translation=False)
    finally:
        conductor_module.open_camera = real_open
    world = synth_pose(PoseSolver())

    def frame(k: int) -> None:
        c._handle_pose(PoseFrame(valid=True, timestamp_ms=k, world_landmarks=world), k, HandsFrame(timestamp_ms=k))
        c._handle_face(FaceFrame(valid=False, timestamp_ms=k), None)

    def pose_packets() -> list[OscMessage]:
        return [OscMessage(b) for b in _drain(pose_rx)]

    for k in range(3):
        frame(k)
    poses, faces = pose_packets(), _drain(face_rx)
    rep.check(len(poses) == 3 and all(m.address == "/kai/pose/Kai_LiveTracking" and m.params[0] == 1.0
                                      and len(m.params) == 421 for m in poses)
              and len(faces) == 3 and all(b"Kai_LiveTracking_Face" in f for f in faces),
              f"sending: {len(poses)} pose packets on /kai/pose/Kai_LiveTracking (421 floats, present=1), "
              f"{len(faces)} face packets as Kai_LiveTracking_Face")
    last_sent = poses[-1].params[1:]

    c.sending = False
    for k in range(3, 8):
        frame(k)
    poses, faces = pose_packets(), _drain(face_rx)
    rep.check(len(poses) == 1 and poses[0].params[0] == 0.0 and poses[0].params[1:] == last_sent,
              f"Stop sending: {len(poses)} pose packet over 5 frames - present=0, the last pose sent")
    rep.check(not faces, f"... and no face packet ({len(faces)}): Unreal keeps the last expression")

    c.sending = True
    frame(8)
    poses, faces = pose_packets(), _drain(face_rx)
    rep.check(len(poses) == 1 and poses[0].params[0] == 1.0 and len(faces) == 1,
              "Resume sending: present=1 and the face channel again")

    c.sending = False
    frame(9)
    pose_packets()
    send_tracking_hold(c)
    rep.check(not pose_packets(), "camera stop while muted: nothing more (already holding)")

    # A second conductor: stopped while sending -> the held frame.
    conductor_module.open_camera = lambda *_a, **_k: _FakeCap()
    try:
        c2 = conductor_module.Conductor(None, pose_port=pose_rx.getsockname()[1],
                                        face_port=face_rx.getsockname()[1], root_translation=False)
    finally:
        conductor_module.open_camera = real_open
    c = c2
    frame(0)
    sent = pose_packets()[-1].params[1:]
    _drain(face_rx)
    send_tracking_hold(c2)
    poses, faces = pose_packets(), _drain(face_rx)
    rep.check(len(poses) == 1 and poses[0].params[0] == 0.0 and poses[0].params[1:] == sent and not faces,
              "camera stop while sending: one present=0 with the last pose, no face packet")
    rep.check(c2.pose_encoder.client._sock.fileno() == -1, "the stopped conductor's pose socket is closed")
    pose_rx.close()
    face_rx.close()


# ---- 3 ---------------------------------------------------------------------------

def check_procedural_mute(motion, rep: Report) -> None:
    print("\n3. Procedural lane: Stop / Resume sending")
    log: list = []
    created: list = []
    lanes = ProceduralLane(make_player_factory(log, created))
    lanes.start()
    lanes.deliver(lanes.epoch, motion, "A")
    time.sleep(0.15)
    player = lanes.player
    clip_start = player._clip_start
    before = len(log)
    last_sent = log[-1][4]
    lanes.set_sending(False)
    time.sleep(0.2)
    muted = log[before:]
    # The tick in flight when the flag flipped may still send one present=1.
    held = [e for e in muted if e[1] == 0.0]
    rep.check(len(held) == 1 and muted[-1][1] == 0.0 and len(muted) <= 2,
              f"Stop sending: {len(muted)} packet(s) after the switch, the last one present=0, then silence")
    rep.check(held and held[0][4][1:] == (muted[0][4][1:] if len(muted) == 2 else last_sent[1:]),
              "... carrying the last pose sent")
    rep.check(player.current is not None and player.current.label == "A" and player._clip_start == clip_start,
              "the clip plays on while muted (same clip, same clock)")
    n = len(log)
    lanes.set_sending(True)
    time.sleep(0.1)
    rep.check(len(log) > n and all(e[1] == 1.0 for e in log[n:]), "Resume sending: present=1 again")

    lanes.set_sending(False)
    time.sleep(0.05)
    err = lanes.restart_player(carry=True)
    n = len(log)
    time.sleep(0.15)
    rep.check(err is None and lanes.player is not player and lanes.player.sending is False and len(log) == n,
              "a restarted player inherits the mute: it plays, but sends nothing")
    err = lanes.restart_player(carry=False)
    rep.check(err is None and len(log) == n, "Stop playback while muted: nothing more is sent")
    lanes.set_sending(True)
    lanes.shutdown()


# ---- 4 ---------------------------------------------------------------------------

def check_in_flight(rt: Retargeter, rep: Report) -> None:
    print("\n4. A generation in flight across Stop playback")
    log: list = []
    created: list = []
    events: queue.Queue = queue.Queue()
    lanes = ProceduralLane(make_player_factory(log, created))
    lanes.start()

    def wait_for(kind: str, item_id: int, timeout: float = 10.0):
        deadline = time.perf_counter() + timeout
        seen = []
        while time.perf_counter() < deadline:
            try:
                k, payload = events.get(timeout=0.1)
            except queue.Empty:
                continue
            seen.append((k, payload))
            pid = payload[0] if isinstance(payload, tuple) else payload
            if k == kind and pid == item_id:
                return payload, seen
        return None, seen

    with tempfile.TemporaryDirectory() as tmp, FakeKimodo(delay_s=1.0) as fake:
        cache = ClipCache(Path(tmp) / "cache")
        lane = Lane(KimodoClient(fake.url), cache, rt)
        worker = GenerationWorker(lambda: lane, lanes, lambda k, p=None: events.put((k, p)), lambda: False)
        req1 = GenerationRequest.build("A person waves", seed=0, seconds=2.0)
        req2 = GenerationRequest.build("A person jumps", seed=0, seconds=2.0)
        first = Item(id=1, title=req1.prompt, epoch=lanes.epoch, request=req1)
        second = Item(id=2, title=req2.prompt, epoch=lanes.epoch, request=req2)
        worker.submit(first)
        worker.submit(second)
        got, _ = wait_for("generating", 1)
        rep.check(got is not None, "the first request is generating (fake Spark, 1 s)")
        err = lanes.restart_player(carry=False)
        rep.check(err is None, "Stop playback while it is in flight")
        fetched, _ = wait_for("fetched", 1)
        rep.check(fetched is not None and fetched[3] is False,
                  "the in-flight request finishes but is NOT delivered to the player")
        rep.check(len(cache.entries()) == 1, f"... and lands in the cache ({len(cache.entries())} clip)")
        cancelled, _ = wait_for("cancelled", 2)
        rep.check(cancelled is not None and fake.requests == 1,
                  f"the request waiting behind it is cancelled, never sent (Spark saw {fake.requests} request)")
        rep.check(not presents(log, "prompt"), "nothing was ever sent by the procedural lane")

        third = Item(id=3, title=req1.prompt, epoch=lanes.epoch, request=req1)
        worker.submit(third)
        fetched, _ = wait_for("fetched", 3)
        ok = fetched is not None and fetched[3] is True and fetched[2].get("source") == "cache"
        rep.check(ok and fake.requests == 1,
                  f"the same prompt later: a cache hit, delivered to the player "
                  f"({fetched[2] if fetched else 'no event'})")
        lanes.shutdown()


# ---- 5 ---------------------------------------------------------------------------

def check_queue_edit(motion, rep: Report) -> None:
    print("\n5. Queue editing and player restart")
    log: list = []
    created: list = []
    lanes = ProceduralLane(make_player_factory(log, created))
    lanes.start()
    clips = {name: held_in_place(motion) for name in "ABCD"}   # distinct objects, as the GUI hands over
    for name in "ABCD":
        lanes.deliver(lanes.epoch, clips[name], name)
    time.sleep(0.1)
    player = lanes.player
    rep.check(player.current is not None and player.current.label == "A" and player.queued == 3,
              f"A plays, B C D queued ({player.queued})")
    lanes.rearrange(lambda pending: [pending[2], pending[0]])      # D first, C removed
    labels = [c.label for c in player.clear_pending()]
    rep.check(labels == ["D", "B"], f"rearrange: remove C, move D up -> {labels}")
    for name in "BC":
        lanes.deliver(lanes.epoch, clips[name], name)

    epoch = lanes.epoch
    err = lanes.restart_player(carry=True)
    time.sleep(0.1)
    new = lanes.player
    pending = [c.label for c in new.clear_pending()]
    rep.check(err is None and new is not player and not player._thread.is_alive() and lanes.epoch == epoch,
              "restart with new settings: old player stopped and replaced, same session")
    rep.check(new.current is not None and new.current.label == "A" and pending == ["B", "C"],
              f"... carrying the current clip (A, from its start) and the queue in order ({pending})")
    err = lanes.restart_player(carry=False)
    rep.check(err is None and lanes.epoch == epoch + 1 and lanes.player.current is None and not lanes.player.queued,
              "Stop playback: a fresh, empty player in a new session")
    rep.check(not lanes.deliver(epoch, clips["A"], "late"), "a clip from the old session is refused")
    lanes.shutdown()


# ---- 6 ---------------------------------------------------------------------------

def check_text_and_hold(motion, rep: Report) -> None:
    print("\n6. Generation-time text, stay in place")
    now = 100.0
    cases = [
        (Item(1, "t", 0, state=WAITING), 2, "waiting (2nd in line)"),
        (Item(1, "t", 0, state=GENERATING, started_at=96.8), None, "generating… 3.2 s"),
        (Item(1, "t", 0, state=READY, source="spark", gen_s=5.8, transfer_s=0.4, queue_s=0.0), None,
         "5.8 s gen + 0.4 s link"),
        (Item(1, "t", 0, state=READY, source="cache", gen_s=7.276, created="2026-10-07T17:41:50"), None,
         "7.3 s gen · cache 10-07 17:41"),
        (Item(1, "t", 0, state=READY, source="server cache", gen_s=2.9), None, "2.9 s gen · server cache"),
        (Item(1, "t", 0, state=READY, source="file"), None, "file"),
        (Item(1, "t", 0, state=READY, source="cache"), None, "gen time unknown · cache"),
        (Item(1, "t", 0, state=FAILED, error="Spark not reachable: refused"), None, "Spark not reachable: refused"),
        (Item(1, "t", 0, state=CANCELLED), None, "—"),
    ]
    bad = [(want, got) for item, pos, want in cases if (got := generation_time_text(item, now, pos)) != want]
    rep.check(not bad, f"every state reads as intended{'' if not bad else f': {bad}'}")

    held = held_in_place(motion)
    p0, p1 = motion.pelvis_pos, held.pelvis_pos
    rep.check(np.ptp(p1[:, :2], axis=0).max() == 0.0 and np.array_equal(p1[:, 2], p0[:, 2])
              and np.ptp(p0[:, :2], axis=0).max() > 1.0 and held.local_quats is motion.local_quats,
              f"stay in place: pelvis X/Y pinned to frame 0 (the clip travels "
              f"{np.ptp(p0[:, :2], axis=0).max():.0f} cm), height and rotations untouched, original unchanged")


def main() -> int:
    rt = Retargeter(load_soma77())
    lane = Lane(KimodoClient("http://127.0.0.1:1"), ClipCache(Path(tempfile.gettempdir()) / "unused"), rt)
    motion, _conv = lane.motion_from_npz(REAL_FIXTURE.read_bytes())
    assert len(STREAMED_BONES) == 60
    rep = Report()
    check_side_by_side(motion, rep)
    check_tracking_mute(rep)
    check_procedural_mute(motion, rep)
    check_in_flight(rt, rep)
    check_queue_edit(motion, rep)
    check_text_and_hold(motion, rep)
    print(f"\n{'ALL PASS' if not rep.failures else f'{rep.failures} FAILURE(S)'} (gui checks 1-6)")
    return 1 if rep.failures else 0


if __name__ == "__main__":
    sys.exit(main())
