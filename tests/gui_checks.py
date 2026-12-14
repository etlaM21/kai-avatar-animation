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
7. The Prompt tab's Sequencer (gui_sequencer.SequencerLane, 2026-12-09) on the real player
   and a fake Spark: Send generates nothing; Play plays the first block and generates the
   rest in timeline order; auto-continue with loop sequence; a reorder while playing;
   manual mode loops until Continue, which takes effect at the end of the pass (the seamless
   point); every block generated to continue the one before it; a next block not ready yet - the
   current one loops, never a gap; a failed block is skipped; the end of a sequence that
   does not loop holds once; nothing is requested outside a session; the Queue taking the
   player over; JSON save/load (and refusals); a block's ID equals its cached clip's.
8. The Queue, seamless (2026-12-14): each request continues the clip before it in play
   order (its history is that clip's last frames), waits while its predecessor is being
   generated again, is generated again if re-chained while in flight; an Interrupt cuts
   the clip on air a safe distance ahead and hands the queued clips back.
8b. The Sequencer's seamless loops: loop sequence - the last block ends on block 1's first
   N frames and block 1 plays from frame N after the wrap; auto-continue off - every block
   starts and ends on block 1's home window, so it loops onto itself without a jump.

Exit code 1 on any failure.
"""
from __future__ import annotations

import json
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
from remote_kimodo_service import kimodo_contract as contract  # noqa: E402
from remote_kimodo_service.kimodo_contract import GenerationRequest  # noqa: E402
from remote_kimodo_service.player import LoopPlayer, Sender  # noqa: E402
from solver_checks import synth_pose  # noqa: E402
from gui_sequencer import (  # noqa: E402
    FAILED as SEQ_FAILED, PENDING as SEQ_PENDING, SequencerLane, block_id, request_from_dict,
)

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


# ---- 7 ---------------------------------------------------------------------------

class SeqHarness:
    """gui.py's event pump for the Sequencer, without Tk: the generation thread's and the
    player's events, handed to SequencerLane on this one thread, plus its tick() - what
    App._drain_events and App._poll do."""

    def __init__(self, seq: SequencerLane, events: queue.Queue) -> None:
        self.seq = seq
        self.events = events
        self.started: list[tuple[str, float]] = []     # (block title, when) in on-air order
        self.fetched: list[str] = []
        self.failed: list[str] = []
        self.foreign = 0                               # 'started' events that were not ours
        self.ended = False

    def titles(self) -> list[str]:
        return [t for t, _ in self.started]

    def pump(self, seconds: float, until=None) -> bool:
        deadline = time.perf_counter() + seconds
        while True:
            while True:
                try:
                    kind, payload = self.events.get_nowait()
                except queue.Empty:
                    break
                if kind == "seq_fetched":
                    block = self.seq.find(payload[0])
                    self.seq.on_fetched(*payload)
                    self.fetched.append(block.title if block else "?")
                elif kind == "seq_failed":
                    block = self.seq.find(payload[0])
                    self.seq.on_failed(*payload)
                    self.failed.append(block.title if block else "?")
                elif kind == "started":
                    if self.seq.on_started(*payload):
                        self.started.append((self.seq.playing_block().title, time.perf_counter()))
                    else:
                        self.foreign += 1
            self.ended = self.seq.tick() or self.ended
            if until is not None and until():
                return True
            if time.perf_counter() >= deadline:
                return until() if until is not None else True
            time.sleep(0.01)


def make_seq_player_factory(log: list, created: list, events: queue.Queue):
    """As make_player_factory, plus gui.py's on_start: every clip taken posts 'started'."""
    def make() -> LoopPlayer:
        sender = Sender(face=False)
        sender.pose.client = _OscLog(log)
        player = LoopPlayer(sender)
        player.on_start = lambda clip: events.put(("started", (id(clip.motion), time.perf_counter(), player.speed)))
        created.append(player)
        return player
    return make


def _max_gap(log: list, since: float) -> float:
    times = [e[2] for e in list(log) if e[2] >= since]
    return max((b - a for a, b in zip(times, times[1:])), default=0.0)


def check_sequencer(rt: Retargeter, motion, rep: Report) -> None:
    print("\n7. Sequencer: a timeline of prompts on the one player")
    log: list = []
    created: list = []
    events: queue.Queue = queue.Queue()
    A, B, C, D, E = ("A person waves", "A person jumps", "A person kicks", "A person spins", "A person bows")

    def req(text: str):
        return GenerationRequest.build(text, seed=0, seconds=1.0)

    with tempfile.TemporaryDirectory() as tmp, FakeKimodo(delay_s=0.4) as fake:
        cache = ClipCache(Path(tmp) / "cache")
        lane = Lane(KimodoClient(fake.url), cache, rt)
        lanes = ProceduralLane(make_seq_player_factory(log, created, events))
        lanes.start()
        post = lambda k, p=None: events.put((k, p))   # noqa: E731
        seq = SequencerLane(lambda: lane, lanes, post, hold=held_in_place)
        h = SeqHarness(seq, events)

        for text in (A, B, C):
            seq.add(req(text))
        h.pump(0.6)
        rep.check(fake.requests == 0 and all(b.state == SEQ_PENDING for b in seq.blocks) and not log,
                  f"Send: 3 blocks on the timeline, nothing generated or sent ({fake.requests} requests)")

        t0 = time.perf_counter()
        seq.begin(0)
        h.pump(8, until=lambda: h.started)
        rep.check(h.titles()[:1] == [A] and h.fetched[:1] == [A],
                  f"Play: the first block is generated and goes on air ({time.perf_counter() - t0:.1f} s)")
        h.pump(8, until=lambda: len(h.fetched) == 3)
        rep.check(h.fetched == [A, B, C] and fake.requests == 3,
                  f"... the rest is generated in the background, in timeline order ({h.fetched})")
        h.pump(8, until=lambda: len(h.started) >= 4)
        first_on_air = h.started[0][1]
        rep.check(h.titles()[:4] == [A, B, C, A],
                  f"auto-continue + loop sequence: {' -> '.join(t.split()[-1] for t in h.titles()[:4])}")
        gap = _max_gap(log, first_on_air)
        rep.check(gap < 0.1 and all(e[1] == 1.0 for e in log),
                  f"... continuous: present=1 throughout, largest gap between packets {gap * 1e3:.0f} ms")

        seq.move(seq.blocks[2].uid, 1)     # A on air: C moves before B
        h.pump(4, until=lambda: len(h.started) >= 5)
        rep.check([b.title for b in seq.blocks] == [A, C, B] and h.titles()[4:5] == [C],
                  "a reorder while A plays: C (moved before B) follows A")

        seq.auto_continue = False
        n = len(h.started)
        h.pump(2.5)
        player = lanes.player
        rep.check(len(h.started) == n and player.passes >= 1 and player.queued == 0,
                  f"auto-continue off: C loops ({player.passes} passes), nothing follows by itself")
        c_since = h.started[-1][1]
        seq.continue_()
        h.pump(6, until=lambda: len(h.started) > n)
        took = h.started[-1][1] - c_since if len(h.started) > n else float("inf")
        phase = took % 1.0                  # C is a 1 s clip: a pass boundary is a whole second
        at_end = min(phase, 1.0 - phase) < 0.12
        rep.check(h.titles()[-1] == B and at_end,
                  f"Continue: the next block (B) follows at the END of C's pass, the seamless point "
                  f"({took:.2f} s after C went on air, a 1 s clip)")

        seq.auto_continue = True
        fake.delay_s = 1.6
        seq.add(req(D), 3)                  # after B (on air), not generated yet
        t_b = h.started[-1][1]
        since = time.perf_counter()
        h.pump(8, until=lambda: h.titles()[-1] == D)
        waited = h.started[-1][1] - t_b
        gap = _max_gap(log, since)
        rep.check(h.titles()[-1] == D and waited > 1.3 and gap < 0.1,
                  f"the next block not ready yet: B loops until D is ({waited:.1f} s on B, a 1 s clip), "
                  f"largest gap {gap * 1e3:.0f} ms")
        fake.delay_s = 0.4

        seq.loop_sequence = False
        n_log = len(log)
        h.pump(4, until=lambda: h.ended)
        tail = [e[1] for e in log[n_log:]]
        h.pump(0.3)
        rep.check(h.ended and not seq.active and seq.finished and tail and tail[-1] == 0.0
                  and tail.count(0.0) == 1 and len(log) == n_log + len(tail),
                  "loop sequence off: the last block (D) plays out, one present=0, then silence")

        requests = fake.requests
        seq.add(req(E))
        h.pump(0.8)
        rep.check(fake.requests == requests and seq.blocks[-1].state == SEQ_PENDING,
                  "after the end, a new block is not requested until Play")

        fake.fail_prompts = {E}
        h.ended = False
        n = len(h.started)
        t0 = time.perf_counter()
        seq.begin(0)
        h.pump(10, until=lambda: h.ended or not seq.active)
        session = h.titles()[n:]
        rep.check(h.started[n][1] - t0 < 0.2 if len(h.started) > n else False,
                  "Play again: generated blocks go on air at once, no Spark needed")
        rep.check(h.failed == [E] and session == [A, C, B, D],
                  f"a failing block (E) is requested once, marked failed, and skipped: {session}")
        fake.fail_prompts = set()

        seq.begin(0)
        h.pump(3, until=lambda: lanes.player.queued == 1)
        released = seq.release()
        rep.check(released and not seq.active and lanes.player.queued == 0 and lanes.player.loop is True,
                  "the Queue takes over: the waiting block is taken back, the Queue's loop restored")
        n_foreign = h.foreign
        lanes.deliver(lanes.epoch, held_in_place(motion), "queue clip")
        h.pump(3, until=lambda: h.foreign > n_foreign)
        rep.check(h.foreign > n_foreign, "... and the Queue's clip goes on air as the Queue's, not the sequence's")

        # A block's ID is its (chained) clip's cache key: the tile in "Generated motion" (named
        # from the file) and the block on the timeline read the same.
        entries = cache.entries()
        keys = {"#" + e.path.stem.rsplit("__", 1)[-1][:6] for e in entries}
        made = [b for b in seq.blocks if b.made is not None and b.state == "ready"]
        plain_ok = all(block_id(request_from_dict(e.meta)) == "#" + e.path.stem.rsplit("__", 1)[-1][:6]
                       for e in entries if not e.meta.get("history_frames"))
        rep.check(bool(made) and all(b.ident in keys for b in made) and plain_ok,
                  f"every generated block's ID is its cached clip's file key ({len(made)} blocks, {len(entries)} clips)")

        data = json.loads(json.dumps(seq.to_json()))
        seq2 = SequencerLane(lambda: lane, lanes, post, hold=held_in_place)
        seq2.load_json(data)
        same = ([b.request for b in seq2.blocks] == [b.request for b in seq.blocks]
                and (seq2.auto_continue, seq2.loop_sequence, seq2.stay_in_place)
                == (seq.auto_continue, seq.loop_sequence, seq.stay_in_place))
        rep.check(same and seq2.blocks[0].ident == "#······" and len(seq2.blocks) == len(seq.blocks),
                  f"JSON: save -> load gives the same {len(seq2.blocks)} blocks, IDs and settings")
        bad = [{"format": "something else", "version": 1, "blocks": []},
               {**data, "version": 99},
               {**data, "blocks": [{**data["blocks"][0], "num_frames": 400}]},
               {**data, "blocks": [{k: v for k, v in data["blocks"][0].items() if k != "prompt"}]},
               {**data, "blocks": "not a list"}]
        refused = 0
        for d in bad:
            try:
                seq2.load_json(d)
            except ValueError:
                refused += 1
        rep.check(refused == len(bad) and len(seq2.blocks) == len(seq.blocks),
                  f"JSON: {refused}/{len(bad)} broken files refused, the timeline left as it was")
        seq2.close()
        seq.close()
        lanes.shutdown()


def check_queue_seamless(rt: Retargeter, rep: Report) -> None:
    print("\n8. The Queue, seamless: chained requests, waiting, re-chaining, Interrupt")
    log: list = []
    created: list = []
    events: queue.Queue = queue.Queue()
    lanes = ProceduralLane(make_player_factory(log, created))
    lanes.start()
    seen: list = []

    def wait_for(kind: str, item_id: int, timeout: float = 10.0):
        deadline = time.perf_counter() + timeout
        for k, payload in seen:
            if k == kind and (payload[0] if isinstance(payload, tuple) else payload) == item_id:
                seen.remove((k, payload))
                return payload
        while time.perf_counter() < deadline:
            try:
                k, payload = events.get(timeout=0.05)
            except queue.Empty:
                continue
            if k == kind and (payload[0] if isinstance(payload, tuple) else payload) == item_id:
                return payload
            seen.append((k, payload))
        return None

    def item(i: int, text: str, after=None, seconds: float = 2.0, **kw) -> Item:
        r = GenerationRequest.build(text, seed=0, seconds=seconds)
        return Item(id=i, title=text, epoch=lanes.epoch, request=r, after=after, **kw)

    with tempfile.TemporaryDirectory() as tmp, FakeKimodo(delay_s=0.2) as fake:
        lane = Lane(KimodoClient(fake.url), ClipCache(Path(tmp) / "cache"), rt)
        worker = GenerationWorker(lambda: lane, lanes, lambda k, p=None: events.put((k, p)), lambda: False)
        a = item(1, "A person walks forward")
        b = item(2, "A person waves", after=a)
        worker.submit(a)
        worker.submit(b)
        fa, fb = wait_for("fetched", 1), wait_for("fetched", 2)
        hist = b.clip is not None and fake.requests == 2
        rep.check(fa is not None and fb is not None and fb[3] and fb[2].get("chained") and hist
                  and a.delivered and b.delivered and not fa[2].get("chained"),
                  "the first request is plain; the next continues it (chained), both delivered in order")

        # Waiting: the predecessor is being generated again -> the successor waits for it.
        c = item(3, "A person jumps", after=b)
        b.back_to_waiting()
        worker.submit(c)
        time.sleep(0.6)
        waited = fake.requests == 2 and c.state == WAITING and not c.delivered
        worker.submit(b)
        fb2, fc = wait_for("fetched", 2), wait_for("fetched", 3)
        rep.check(waited and fb2 is not None and fc is not None and fc[3],
                  "a request whose predecessor is generated again waits behind it, then continues it")

        # Re-chained while generating: not delivered, asked to go again.
        fake.delay_s = 0.8
        d = item(4, "A person kicks", after=c)
        worker.submit(d)
        wait_for("generating", 4)
        d.after = b                          # the main thread moved it meanwhile
        again = wait_for("rechain", 4)
        rep.check(again is not None and not d.delivered,
                  "re-chained while in flight: not delivered, generated again behind its new predecessor")
        fake.delay_s = 0.2

        # Interrupt: cut the clip on air.
        lanes.restart_player(carry=False)
        e = item(5, "A person walks forward", seconds=4.0)       # epoch: item() reads the new one
        q = item(6, "A person waves", after=e)
        worker.submit(e)
        worker.submit(q)
        wait_for("fetched", 5)
        wait_for("fetched", 6)
        time.sleep(0.3)
        worker.latency_s = 0.4
        i = item(7, "A person jumps", seconds=1.0, interrupt=True)
        player = lanes.player
        _cur, pos_before = player.position()
        worker.submit(i, urgent=True)
        spliced = wait_for("spliced", 7)
        ok = spliced is not None
        cut = spliced[2] if ok else None
        drained_q = ok and len(spliced[1]) == 1           # q, which followed e's old end
        rep.check(ok and cut is not None and cut > pos_before + 1 and i.delivered and drained_q,
                  f"Interrupt: generated from the clip on air, spliced at frame {cut} (playback was at "
                  f"{pos_before:.0f}); the clip queued behind it is handed back to be chained again")
        t0 = time.perf_counter()
        started_label = None
        while time.perf_counter() - t0 < 3.0 and started_label != "A person jumps":
            started_label = lanes.player.current.label if lanes.player.current else None
            time.sleep(0.02)
        rep.check(started_label == "A person jumps", "... and goes on air at the cut")
    lanes.shutdown()


def _wrap_step_ratio(clip) -> float:
    """A clip looped onto itself: the largest joint step across the wrap (last frame ->
    frame 0) over the largest step inside the clip."""
    p = clip.posed_joints
    inside = np.linalg.norm(np.diff(p, axis=0), axis=-1).max()
    wrap = np.linalg.norm(p[0] - p[-1], axis=-1).max()
    return float(wrap / max(inside, 1e-6))


def check_sequencer_loops(rt: Retargeter, rep: Report) -> None:
    print("\n8b. The Sequencer's seamless loops")
    log: list = []
    created: list = []
    events: queue.Queue = queue.Queue()
    with tempfile.TemporaryDirectory() as tmp, FakeKimodo(delay_s=0.1) as fake:
        lane = Lane(KimodoClient(fake.url), ClipCache(Path(tmp) / "cache"), rt)
        lanes = ProceduralLane(make_seq_player_factory(log, created, events))
        lanes.start()
        seq = SequencerLane(lambda: lane, lanes, lambda k, p=None: events.put((k, p)), hold=held_in_place)
        h = SeqHarness(seq, events)
        A, B, C = "A person walks forward", "A person waves", "A person jumps"
        for text in (A, B, C):
            seq.add(GenerationRequest.build(text, seed=0, seconds=1.0))
        seq.begin(0)
        h.pump(10, until=lambda: all(b.state == "ready" for b in seq.blocks) and len(h.started) >= 4)
        a, b, c = seq.blocks
        head_a = contract.MotionWindow.head(a.clip, 8).digest() if a.clip is not None else None
        closing_ok = c.made is not None and c.made.closing is not None and c.made.closing.digest() == head_a
        chain_ok = (b.made.history.digest() == contract.MotionWindow.tail(a.clip, 8).digest()
                    and c.made.history.digest() == contract.MotionWindow.tail(b.clip, 8).digest())
        wrapped = [m for _uid, m in seq._in_player.values()]
        player = lanes.player
        second_a = h.titles()[3:4] == [A] and player.current is not None and \
            player.current.motion.num_frames == a.motion.num_frames - 8
        rep.check(chain_ok and closing_ok and second_a,
                  "loop sequence: B continues A, C continues B and ends on A's first 8 frames; after the "
                  f"wrap A plays from frame 8 ({player.current.motion.num_frames if player.current else '?'} "
                  f"of {a.motion.num_frames} frames)")

        seq.auto_continue = False
        h.pump(10, until=lambda: all(x.made is not None and x.made.closing is not None
                                     and x.made.history is not None
                                     and x.made.history.digest() == x.made.closing.digest()
                                     for x in seq.blocks if x.uid != seq.playing_uid))
        home = contract.MotionWindow.head(a.base_clip, 8).digest()
        others = [x for x in seq.blocks if x.uid != seq.playing_uid]
        same_home = all(x.made.history.digest() == home == x.made.closing.digest() for x in others)
        ratios = [_wrap_step_ratio(x.clip) for x in others]
        rep.check(bool(others) and same_home and max(ratios) < 1.5,
                  f"auto-continue off: every block starts and ends on A's home window (one plain A for it); "
                  f"each loops onto itself without a jump (wrap step / largest inside step: "
                  f"{', '.join(f'{r:.2f}' for r in ratios)})")
        seq.close()
        lanes.shutdown()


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
    check_sequencer(rt, motion, rep)
    check_queue_seamless(rt, rep)
    check_sequencer_loops(rt, rep)
    print(f"\n{'ALL PASS' if not rep.failures else f'{rep.failures} FAILURE(S)'} (gui checks 1-8)")
    return 1 if rep.failures else 0


if __name__ == "__main__":
    sys.exit(main())
