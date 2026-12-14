"""
gui.py - Tkinter control surface for both motion lanes.

Two tabs, one per lane - views only, showing a tab starts or stops nothing:

    Tracking   the webcam lane: drives a Conductor (conductor.py), exactly as this GUI
               always has.
    Prompt     the procedural lane: a front end to procedural_conductor's pieces
               (Lane, parse_prompt, LoopPlayer) - a prompt goes to the Spark (or the
               cache), is retargeted and played into Unreal. Two sub-tabs, two views of
               the one player (the last one used wins): Queue (prompts play as they
               arrive) and Sequencer (a timeline of prompts, gui_sequencer.py, 2026-12-09).

Both lanes run and send at the same time (2026-10-16): same ports (OSC 9001, Live Link
Face 11111), each to its own Live Link subjects (live_link/subjects.py), and Unreal
picks or mixes them. The status report along the bottom has one row per lane, and a
button that mutes that lane ("Stop sending") without stopping it: the lane's last
frame goes out once more with present=0, so Unreal holds it, then nothing until
Resume. Stopping a lane (camera Stop, Stop playback) leaves the same held frame.

This is still a WRAPPER. It reimplements no tracking, solving, retargeting or network
logic. The webcam lane is reached through:
    - live attribute assignment (conductor.face_smoother.alpha, etc.) for parameters
      that are safe to change on a running instance, and
    - constructor kwargs, for everything that must be baked in at startup (camera,
      model paths, ports/IPs, detection thresholds) - changing any of those tears the
      pipeline down and builds a fresh one.
Conductor owns the camera and calls cv2.imshow()/cv2.waitKey() itself, so getting
frames into a Tk widget and stopping the pipeline cleanly both go through a small set
of monkeypatches installed on the shared cv2 module before the first Conductor is
ever constructed - see install_cv2_patches(). Conductor has one hook for this GUI, its
`sending` flag (the mute); `python conductor.py --debug --camera 1` behaves exactly as
before.

The procedural lane is reached through procedural_conductor.Lane.fetch_detailed() and
player.LoopPlayer.clear_pending() / .sending / .hold_last(), small hooks added for this
GUI (each explained where it is defined); the CLI behaves exactly as before.

Threads (CLAUDE.md, "gui.py"): Tk widgets are only ever touched on the main thread.
Everything else - the conductor loop, the 60 Hz player, generation, the Spark health
check, and every stop or restart that joins a thread - runs on its own thread and
reports back through one event queue the main thread drains via root.after.

Run with the module's venv interpreter, from the module root (the .task model is
found in mirroring/ wherever you start it from):
    .\\venv\\Scripts\\python.exe gui.py
"""
from __future__ import annotations

import dataclasses
import math
import os
import queue
import sys
import threading
import time
import tkinter as tk
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable

import cv2
from PIL import Image, ImageTk

# The live lane's flat modules (conductor, pose_solver, ...) import each other by name
# from mirroring/; the shared live_link/ and the procedural lane sit here at the root,
# which is on sys.path already (this file's own folder).
MODULE_ROOT = Path(__file__).resolve().parent
MIRRORING_DIR = MODULE_ROOT / "mirroring"
if str(MIRRORING_DIR) not in sys.path:
    sys.path.insert(0, str(MIRRORING_DIR))

# Patched below, before any Conductor is constructed - draw_landmarks is
# looked up as an attribute of this module object at call time, so patching
# it here reaches conductor.py's calls too without touching that file.
from mediapipe.tasks.python.vision import drawing_utils

from conductor import Conductor, LIVE_LINK_FACE_PORT, POSE_OSC_PORT  # noqa: E402
# Disabled, kept on purpose: see CLAUDE.md, "head_pose_capture.py - disabled".
# from head_pose_capture import HeadPoseCapture
from live_link.subjects import LIVE_TRACKING, PROCEDURAL_GEN  # noqa: E402
from mediapipe_holistic_capture import MediaPipeHolisticCapture  # noqa: E402
from pose_solver import ROOT_DEFAULT_FOV_DEG  # noqa: E402  (read-only: the root translation's default FOV)

from procedural_animation.procedural_conductor import (  # noqa: E402
    DEFAULT_SEED, Fetched, Lane, load_bvh_motion, parse_prompt,
)
from procedural_animation.retarget import Retargeter, RetargetedMotion  # noqa: E402
from procedural_animation.source_skeletons import load_soma77  # noqa: E402
from remote_kimodo_service import kimodo_contract as contract  # noqa: E402
from remote_kimodo_service.clip_cache import DEFAULT_CACHE_DIR, CacheEntry, ClipCache  # noqa: E402
from remote_kimodo_service.kimodo_client import (  # noqa: E402
    DEFAULT_TIMEOUT_S, DEFAULT_URL, GenerationFailed, KimodoClient, SparkUnavailable,
)
from remote_kimodo_service.kimodo_contract import ContractError  # noqa: E402
from remote_kimodo_service.player import Clip, LoopPlayer, Sender  # noqa: E402
# The Prompt tab's Sequencer sub-tab (2026-12-09). It never imports this file back (it
# runs as __main__); what it needs from here is handed to it - see its docstring.
from gui_sequencer import SequencerLane, SequencerView  # noqa: E402

# ---- palette --------------------------------------------------------------
# Dark, technical, flat. Defined once here rather than scattered through the
# layout code below.
BG = "#1b1e23"
BG_PANEL = "#22262d"
BG_INPUT = "#14161a"
FG = "#c9d1d9"
FG_DIM = "#7d8590"
ACCENT = "#3fb950"
ACCENT_DIM = "#2a4a30"
WARN = "#d29922"
ERROR = "#f85149"
BORDER = "#30363d"
FONT_UI = ("Segoe UI", 9)
FONT_MONO = ("Consolas", 9)
FONT_MONO_BOLD = ("Consolas", 9, "bold")
FONT_HEADER = ("Segoe UI", 9, "bold")
FONT_TITLE = ("Segoe UI", 11, "bold")

# Absolute, so the GUI works from any folder; conductor.py itself still looks it up
# relative to where it is started (mirroring/).
DEFAULT_HOLISTIC_MODEL = str(MIRRORING_DIR / "holistic_landmarker.task")

# Smoothing sliders run 0 (raw) .. SMOOTHING_MAX; the smoothers take an EMA alpha,
# which runs the other way. Never 1.0: that is alpha 0, a channel that never moves.
SMOOTHING_MAX = 0.99


def smoothing_to_alpha(smoothing: float) -> float:
    return 1.0 - min(max(smoothing, 0.0), SMOOTHING_MAX)
# DEFAULT_HEAD_POSE_MODEL = "face_landmarker.task"  # disabled - see CLAUDE.md


# Prompt-tab defaults. Each one is the procedural CLI's default, so the GUI and
# `procedural_conductor` behave alike - except loop, which is the REPL's (it always
# loops); the CLI's one-shot mode plays once.
DEFAULT_LOOP = True
DEFAULT_SPEED = 1.0
DEFAULT_RATE = 60.0
DEFAULT_SPARK_URL = os.environ.get("KIMODO_URL", DEFAULT_URL)
DEFAULT_SPARK_TIMEOUT_S = float(os.environ.get("KIMODO_TIMEOUT", DEFAULT_TIMEOUT_S))
DEFAULT_CACHE = Path(os.environ.get("KIMODO_CACHE_DIR", DEFAULT_CACHE_DIR))


# ---- cv2 / drawing_utils monkeypatches -------------------------------------
#
# Conductor is always constructed with show_debug=True (see PipelineController
# below) so it produces an annotated frame every loop - if show_debug were
# False it would never call _draw_debug at all and the preview pane would go
# black. These patches intercept the cv2 calls that _draw_debug and __init__
# make instead of letting them open a real window.
_real_draw_landmarks = drawing_utils.draw_landmarks


def install_cv2_patches(frame_queue: "queue.Queue[object]", stop_event: threading.Event) -> None:
    """Patches the shared cv2 module so Conductor's window/imshow/waitKey
    calls redirect into this GUI instead of opening an OS window.

    Must run before the first Conductor() is constructed - its __init__
    already calls cv2.namedWindow/resizeWindow when show_debug=True.
    """

    def _no_op(*_args, **_kwargs) -> None:
        return None

    def _patched_imshow(_window_name, frame) -> None:
        # maxsize=1, drop-when-full: the GUI must never apply backpressure
        # to the capture loop. Keep the newest frame, not the oldest.
        try:
            frame_queue.put_nowait(frame.copy())
        except queue.Full:
            try:
                frame_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                frame_queue.put_nowait(frame.copy())
            except queue.Full:
                pass

    def _patched_wait_key(_delay: int = 1) -> int:
        # Conductor.run()'s ONLY external exit path is `key == 27` (Esc)
        # returned from this call - there is no separate stop flag it
        # checks. Rather than always returning -1 (which would make the
        # pipeline unstoppable from here), report Esc once stop_event is
        # set, so the wrapper reuses Conductor's own existing break path
        # instead of inventing a new one.
        return 27 if stop_event.is_set() else -1

    cv2.namedWindow = _no_op
    cv2.resizeWindow = _no_op
    cv2.imshow = _patched_imshow
    cv2.waitKey = _patched_wait_key


def set_skeleton_overlay_enabled(enabled: bool) -> None:
    """Toggles the expensive per-frame landmark/mesh drawing that
    _draw_debug does. Skeleton drawing on a 4K frame is genuinely costly -
    this is a real performance control, not just cosmetic. The cv2.putText
    status text in _draw_debug is untouched (cheap, left on always)."""
    drawing_utils.draw_landmarks = _real_draw_landmarks if enabled else (lambda *a, **k: None)


# ---- webcam lane lifecycle ----------------------------------------------------

class PipelineController:
    """Owns construction, threading and teardown of one Conductor instance.

    Restart-required parameters are only ever applied by tearing the whole
    thing down and building a fresh Conductor (and fresh capture objects,
    for simplicity/robustness - construction cost is only paid on an
    explicit Apply & Restart). Live parameters are applied by assigning
    straight onto the attributes of the currently running `conductor`.
    """

    def __init__(self, frame_queue: "queue.Queue[object]") -> None:
        self.frame_queue = frame_queue
        self.stop_event = threading.Event()
        self.conductor: Conductor | None = None
        self.params: dict | None = None      # what the current/last Conductor was built with
        self._thread: threading.Thread | None = None
        self._construction_error: str | None = None
        # The status report's Stop/Resume sending. Kept here, not only on the conductor,
        # so it survives a restart (a new Conductor starts muted if this is off).
        self.sending = True

    def set_sending(self, on: bool) -> None:
        """Main thread. The conductor reads .sending every frame and sends the held
        present=0 frame itself (see conductor.py), so this only flips the flags."""
        self.sending = on
        conductor = self.conductor
        if conductor is not None:
            conductor.sending = on

    @property
    def is_running(self) -> bool:
        return self.conductor is not None and self._thread is not None and self._thread.is_alive()

    @property
    def thread_alive(self) -> bool:
        """Running OR still constructing (model load, camera open)."""
        return self._thread is not None and self._thread.is_alive()

    def take_construction_error(self) -> str | None:
        err, self._construction_error = self._construction_error, None
        return err

    def start(self, params: dict) -> None:
        if self.is_running:
            raise RuntimeError("pipeline already running")
        self.stop_event.clear()
        while True:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
        self.conductor = None
        self.params = params
        self._construction_error = None
        self._thread = threading.Thread(target=self._run, args=(params,), name="conductor", daemon=True)
        self._thread.start()

    def _run(self, params: dict) -> None:
        try:
            holistic_capture = MediaPipeHolisticCapture(
                model_path=params["holistic_model"],
                min_face_detection_confidence=params["h_min_face_detection"],
                min_face_landmarks_confidence=params["h_min_face_landmarks"],
                min_pose_detection_confidence=params["h_min_pose_detection"],
                min_pose_landmarks_confidence=params["h_min_pose_landmarks"],
                min_hand_landmarks_confidence=params["h_min_hand_landmarks"],
            )
            # head_pose_capture is disabled - see CLAUDE.md.
            # head_pose_capture = HeadPoseCapture(
            #     model_path=params["head_pose_model"],
            #     min_face_detection_confidence=params["hp_min_face_detection"],
            #     min_face_presence_confidence=params["hp_min_face_presence"],
            #     min_tracking_confidence=params["hp_min_tracking"],
            # )
            conductor = Conductor(
                holistic_capture,
                # head_pose_capture,
                camera_index=params["camera_index"],
                camera_width=params["camera_width"],
                camera_height=params["camera_height"],
                torso_lean_offset_deg=params["torso_lean_offset_deg"],
                face_ip=params["face_ip"],
                face_port=params["face_port"],
                pose_ip=params["pose_ip"],
                pose_port=params["pose_port"],
                face_smoothing_alpha=params["face_smoothing_alpha"],
                pose_smoothing_alpha=params["pose_smoothing_alpha"],
                show_debug=True,  # must stay True - see module docstring
                root_translation=params.get("root_translation", True),
            )
            # The other root translation settings are plain attributes on the solver
            # (read every frame), so they are set here and changed live later by the
            # Root translation panel. .get() with the defaults: callers that build
            # params themselves (tests\gui_checks.py) need not know these keys.
            conductor.pose_solver.ground_lock = params.get("ground_lock", True)
            conductor.pose_solver.root_gain = params.get("root_gain", 1.0)
            conductor.pose_solver.camera_fov_deg = params.get("camera_fov_deg", ROOT_DEFAULT_FOV_DEG)
            conductor.sending = self.sending
        except Exception as exc:  # noqa: BLE001 - reported to the GUI thread, not swallowed
            self._construction_error = str(exc)
            return

        self.conductor = conductor
        conductor.run()  # blocks until stop_event drives waitKey to return Esc

    def stop(self, join_timeout: float = 2.0) -> bool:
        """Returns True if the pipeline thread actually stopped in time. Blocks for up
        to join_timeout: never call it on the Tk thread."""
        if self._thread is None:
            return True
        self.stop_event.set()
        self._thread.join(timeout=join_timeout)
        stopped = not self._thread.is_alive()
        if stopped:
            if self.conductor is not None:
                send_tracking_hold(self.conductor)
            self.conductor = None
            self._thread = None
        return stopped


def _close_osc_client(client) -> None:
    """python-osc's SimpleUDPClient has no close() and keeps its socket private; without
    this the socket lives until garbage collection. Harmless if the attribute moves."""
    sock = getattr(client, "_sock", None)
    if sock is not None:
        sock.close()


def send_tracking_hold(conductor: Conductor) -> None:
    """Called once the webcam lane's thread has stopped (Stop, Apply & Restart, window
    close). Conductor.run() sends nothing when it stops, so without this Unreal would keep
    the last webcam pose flagged present=1. This sends the pose the conductor last sent
    once more with present=0, so Kai_LiveTracking holds it - unless that already happened
    (the lane was muted). The face channel sends nothing more: Unreal keeps the last
    expression (Malte, 2026-10-16). Also closes the conductor's pose socket, which
    Conductor.run() leaves open. A send that fails is not an error worth stopping for."""
    try:
        if conductor.last_sent_bones and not conductor.holding:
            conductor.pose_encoder.send(conductor.last_sent_bones, present=False)
            conductor.holding = True
    except OSError:
        pass
    finally:
        _close_osc_client(conductor.pose_encoder.client)


# ---- procedural lane: the clips the Prompt tab shows -------------------------

# Item states. Queue: waiting -> generating -> ready -> playing. Then history.
WAITING, GENERATING, READY, PLAYING = "waiting", "generating", "ready", "playing"
PLAYED, NOT_PLAYED, FAILED, CANCELLED = "played", "not played", "failed", "cancelled"
QUEUE_STATES = (WAITING, GENERATING, READY)
# Events can arrive out of order (the 60 Hz thread may start a clip before the
# generation thread's "ready" is processed): a state only ever moves forward.
_STATE_RANK = {WAITING: 0, GENERATING: 1, READY: 2, PLAYING: 3,
               PLAYED: 4, NOT_PLAYED: 4, FAILED: 4, CANCELLED: 4}


@dataclass(eq=False)
class Item:
    """One requested clip, from the moment it is typed to the end of the session.
    Owned by the main thread; the worker only reads request/file/epoch/cancelled."""
    id: int
    title: str
    epoch: int                          # ProceduralLane.epoch it was queued in
    request: contract.GenerationRequest | None = None
    file: Path | None = None            # a BVH / NPZ played offline (Library, Play file...)
    details: str = ""
    state: str = WAITING
    note: str = ""                      # shown instead of the bare state, e.g. "not played - cached"
    started_at: float | None = None     # perf_counter when generation started
    source: str = ""                    # "spark", "server cache", "cache", "file"
    gen_s: float | None = None          # GPU time on the Spark (original, for cached clips)
    transfer_s: float | None = None     # fresh requests only
    queue_s: float | None = None
    created: str | None = None          # when the Spark generated it (meta "created")
    error: str = ""
    held: bool = False                  # played with "stay in place"
    motion: RetargetedMotion | None = None   # the copy handed to the player; freed in history
    cancelled: bool = False             # set on the main thread, read by the worker
    # Seamless queue (2026-12-14): a request is generated to continue the item before it in
    # play order. `after` is that item (main thread writes it; the worker reads it), `clip`
    # the raw Kimodo frames (the worker writes it; the next item's history is cut from it),
    # `delivered` whether this clip is in the player (or played). `interrupt`: cut into the
    # clip on air instead of following the queue.
    after: "Item | None" = None
    clip: contract.KimodoClip | None = None
    delivered: bool = False
    interrupt: bool = False
    chained: bool = False               # generated with a history (shown in the details)

    def advance(self, state: str) -> bool:
        if _STATE_RANK[state] < _STATE_RANK[self.state]:
            return False
        self.state = state
        return True

    def back_to_waiting(self) -> None:
        """Its predecessor changed: it has to be generated again (the one way back)."""
        self.state, self.note, self.delivered, self.motion, self.error = WAITING, "", False, None, ""


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _short_created(created: str | None) -> str:
    """'2026-10-07T17:41:50' -> '10-07 17:41'."""
    if not created or len(created) < 16:
        return ""
    return f"{created[5:10]} {created[11:16]}"


def generation_time_text(item: Item, now: float, line_pos: int | None = None) -> str:
    """The generation-time column. Cached clips show the ORIGINAL generation time,
    which the Spark wrote into the NPZ's meta_json - no cache change was needed."""
    if item.state == WAITING:
        return f"waiting ({_ordinal(line_pos)} in line)" if line_pos else "waiting"
    if item.state == GENERATING:
        return f"generating… {now - (item.started_at or now):.1f} s"
    if item.state == FAILED:
        return item.error
    if not item.source:
        return "—"
    if item.source == "file":
        return "file"
    if item.gen_s is None:
        return f"gen time unknown · {item.source}"
    text = f"{item.gen_s:.1f} s gen"
    if item.source == "spark":
        if item.transfer_s is not None:
            text += f" + {item.transfer_s:.1f} s link"
        if item.queue_s and item.queue_s >= 0.05:
            text += f" + {item.queue_s:.1f} s queued"
        return text
    stamp = _short_created(item.created)
    return f"{text} · {item.source}{' ' + stamp if stamp else ''}"


def timing_from_fetched(f: Fetched) -> dict:
    """Item fields from what Lane.fetch_detailed() returned."""
    r, meta = f.result, f.meta
    if r is None:
        return dict(source="cache", gen_s=meta.get("generation_s"), created=meta.get("created"))
    if r.server_cache:
        # The Spark's own result cache answered (a retry after a client timeout): its
        # header says 0 s, the NPZ still carries the real generation time.
        return dict(source="server cache", gen_s=meta.get("generation_s"), created=meta.get("created"))
    return dict(source="spark", gen_s=r.generation_s if r.generation_s is not None else meta.get("generation_s"),
                transfer_s=r.transfer_s, queue_s=r.queue_s, created=meta.get("created"))


def held_in_place(motion: RetargetedMotion) -> RetargetedMotion:
    """'Stay in place': a copy with no horizontal root motion - the pelvis keeps its
    first-frame X/Y, its height is untouched (that keeps the feet on the floor), so a
    travelling clip loops without jumping back. The same rule as hold_in_place() in the
    frozen procedural_conductor_bvh.py (`--root in-place`), not imported from there
    because that copy must not grow dependants. Rotations are untouched, so the head
    channel is unaffected. A playback layer beyond v1's 'plain' - approved by Malte
    (2026-10-09) as an option, off by default."""
    pelvis = motion.pelvis_pos.copy()
    pelvis[:, :2] = pelvis[0, :2]
    return dataclasses.replace(motion, pelvis_pos=pelvis)


# ---- procedural lane: the player, generation and health threads -----------------
# Tk-free on purpose: tests/gui_checks.py drives these with stub senders.

TRACKING, PROMPT = "tracking", "prompt"     # the two lanes (status report rows)


class ProceduralLane:
    """The generated-motion lane's player, for the GUI.

    Both lanes run side by side (2026-10-16): each sends to its own Live Link subjects,
    so nothing here stops the webcam lane, and nothing there stops this. The player
    lives as long as the window (start() once); restart_player() replaces it for new
    send settings or for Stop playback. epoch numbers a playback session: Stop playback
    bumps it, and a clip only reaches the player if it was queued in the current epoch -
    which is how a generation still in flight across a Stop finishes into the cache but
    is never played. sending is the status report's Stop/Resume sending; every new player
    inherits it.

    start/restart/shutdown block (they join threads): call them from a background
    thread, never the Tk thread. `lock` guards (player, epoch, sending, busy); it is held
    for a few statements and while a new player is made and started, never across a
    join."""

    def __init__(self, make_player: Callable[[], LoopPlayer]) -> None:
        self.make_player = make_player
        self.lock = threading.Lock()
        self.player: LoopPlayer | None = None
        self.epoch = 0
        self.sending = True
        self.busy = False                      # a restart is replacing the player

    def start(self) -> str | None:
        """The first player. Returns None, or a one-line reason it could not start."""
        return self.restart_player(carry=False)

    def set_sending(self, on: bool) -> None:
        """Any thread. The player sends the held present=0 frame itself, on its next tick."""
        with self.lock:
            self.sending = on
            if self.player is not None:
                self.player.sending = on

    @staticmethod
    def _stop_player(player: LoopPlayer) -> bool:
        """LoopPlayer.stop() joins with a timeout but does not say whether the thread
        ended; its thread is private, so this reads it (a stop that silently failed
        would mean two players sending)."""
        player.stop()
        return not player._thread.is_alive()

    def restart_player(self, carry: bool) -> str | None:
        """Replace the player (new send settings, or Stop playback). carry=True hands
        the current clip (from its start) and the queued ones to the new player;
        carry=False is Stop: everything stops (the old player leaves its held present=0
        frame), and the epoch moves on so a clip still generating will not start
        playing afterwards."""
        with self.lock:
            if self.busy:
                return "the procedural player is already restarting"
            old = self.player
            self.busy = True
            if not carry:
                self.epoch += 1
        try:
            clips = []
            if old is not None:
                if carry:
                    # Drain FIRST: with nothing pending the 60 Hz thread cannot take a new
                    # clip, so `current` is stable from here on. Read the other way round,
                    # a clip taken in between would be in neither list - lost.
                    pending = old.clear_pending()
                    current = old.current
                    clips = ([current] if current is not None else []) + pending
                if not self._stop_player(old):
                    return "the procedural player did not stop within 2 s"
            with self.lock:
                try:
                    new = self.make_player()
                    new.sending = self.sending
                    for clip in clips:
                        new.enqueue(clip.motion, clip.label)
                    new.start()
                except Exception as e:  # noqa: BLE001 - bad IP/port: report, never a traceback
                    self.player = None
                    return f"procedural player could not start: {type(e).__name__}: {e}"
                self.player = new
            return None
        finally:
            with self.lock:
                self.busy = False

    def deliver(self, epoch: int, motion: RetargetedMotion, label: str) -> bool:
        """From the generation thread: play this clip if its session is still current."""
        with self.lock:
            if self.busy or self.player is None or epoch != self.epoch:
                return False
            self.player.enqueue(motion, label)
            return True

    def splice(self, epoch: int, motion: RetargetedMotion, label: str, cut_from: Clip,
               at_frame: int) -> tuple[bool, list[Clip]]:
        """Interrupt, from the generation thread: LoopPlayer.splice if the session is current."""
        with self.lock:
            if self.busy or self.player is None or epoch != self.epoch:
                return False, []
            return self.player.splice(motion, label, cut_from, at_frame)

    def rearrange(self, arrange: Callable[[list[Clip]], list[Clip]]) -> None:
        """Remove / reorder clips already handed to the player (LoopPlayer.clear_pending,
        then enqueue the result). If a pass ends in the instant between the two, the
        current clip just plays one more pass (or, with loop off, the next clip starts a
        tick later) - nothing is lost or played twice."""
        with self.lock:
            if self.busy or self.player is None:
                return
            for clip in arrange(self.player.clear_pending()):
                self.player.enqueue(clip.motion, clip.label)

    def shutdown(self) -> None:
        """Window close: stop the player (it leaves its held present=0 frame)."""
        with self.lock:
            player, self.player = self.player, None
            self.epoch += 1
        if player is not None:
            self._stop_player(player)


class GenerationWorker:
    """procedural_conductor's `generation` thread, for the GUI: ONE request in flight,
    FIFO (an Interrupt goes first). cache -> HTTP -> validate -> retarget -> cache write
    (all inside Lane.fetch_detailed) -> ProceduralLane.deliver. Every outcome is posted as
    an event; nothing here ever raises out of the thread or touches Tk.

    Seamless (2026-12-14): a request continues its item's `after` - history = the last N
    frames of that item's clip - and is delivered only behind it: if the predecessor has
    not been delivered yet (it is being generated again), the item waits its turn again;
    if the main thread re-chained the item while it was generating, it posts "rechain"
    instead of delivering. An Interrupt cuts the clip on air at
        cut = its current frame + 1 + ceil(latency estimate x fps x speed) + MARGIN_FRAMES
    with the history = the N frames before the cut; LoopPlayer.splice refuses it if
    playback reached the cut meanwhile, and it is generated again with a later cut."""

    MARGIN_FRAMES = 6
    MAX_INTERRUPT_ATTEMPTS = 4

    def __init__(self, get_lane: Callable[[], Lane], procedural: ProceduralLane,
                 post: Callable[[str, object], None], stay_in_place: Callable[[], bool],
                 history_frames: int = contract.DEFAULT_HISTORY_FRAMES) -> None:
        self.get_lane = get_lane
        self.procedural = procedural
        self.post = post
        self.stay_in_place = stay_in_place
        self.history_frames = history_frames
        self.latency_s = 3.0                   # moving average of fresh generations (Spark + link)
        # id(motion handed to the player) -> its raw clip: what an Interrupt cuts the history from.
        self.sources: dict[int, contract.KimodoClip] = {}
        self._jobs: deque[Item | None] = deque()
        self._cv = threading.Condition()
        self._thread = threading.Thread(target=self._run, name="generation", daemon=True)
        self._thread.start()

    def submit(self, item: Item, urgent: bool = False) -> None:
        with self._cv:
            if urgent:
                self._jobs.appendleft(item)
            else:
                self._jobs.append(item)
            self._cv.notify()

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._jobs:
                    self._cv.wait()
                item = self._jobs.popleft()
            if item is None:
                return
            if self._waits(item):
                # Its predecessor is being generated again: behind it in the line. Only
                # waiting items left would spin, hence the short pause.
                with self._cv:
                    self._jobs.append(item)
                    only_waiting = all(j is not None and self._waits(j) for j in self._jobs)
                if only_waiting:
                    time.sleep(0.05)
                continue
            self._process(item)

    @staticmethod
    def _waits(item: Item) -> bool:
        p = item.after
        return (item.request is not None and not item.interrupt and not item.cancelled
                and p is not None and not p.delivered and p.state in (WAITING, GENERATING))

    def _history(self, item: Item) -> contract.MotionWindow | None:
        p = item.after
        if p is None or not p.delivered or p.clip is None or p.clip.smooth_root_pos is None:
            return None              # nothing before it, a file, or a contract-v1 clip: plain
        n = min(self.history_frames, p.clip.num_frames)
        return contract.MotionWindow.tail(p.clip, n)

    def _fetch(self, lane: Lane, req: contract.GenerationRequest):
        fetched = lane.fetch_detailed(req)
        if fetched.clip is not None and fetched.clip.smooth_root_pos is None:
            fetched = lane.fetch_detailed(req, refresh=True)     # v1 cache file: cannot be continued
        if fetched.result is not None and not fetched.result.server_cache:
            self.latency_s = 0.5 * self.latency_s + 0.5 * fetched.result.total_s
        return fetched

    def _process(self, item: Item) -> None:
        if item.request is not None and item.delivered:
            return               # in the line twice (re-chained, then queued again): done already
        if item.cancelled or item.epoch != self.procedural.epoch:
            self.post("cancelled", item.id)
            return
        self.post("generating", (item.id, time.perf_counter()))
        lane = self.get_lane()
        pred = item.after
        clip = None
        try:
            if item.request is not None and item.interrupt:
                self._interrupt(lane, item)
                return
            if item.request is not None:
                history = self._history(item)
                req = item.request
                if history is not None:
                    room = contract.MAX_TOTAL_FRAMES - history.num_frames
                    req = dataclasses.replace(req, num_frames=min(req.num_frames, room)).chained(history)
                fetched = self._fetch(lane, req)
                motion, timing, clip = fetched.motion, timing_from_fetched(fetched), fetched.clip
                timing["chained"] = history is not None
            elif item.file.suffix.lower() == ".bvh":
                motion, timing = load_bvh_motion(item.file, lane.retargeter), dict(source="file")
            else:  # a cached NPZ from the Library, or one picked by hand
                data = item.file.read_bytes()
                motion, _conv = lane.motion_from_npz(data)
                meta = contract.unpack(data).meta
                timing = dict(source="cache", gen_s=meta.get("generation_s"), created=meta.get("created"))
        except SparkUnavailable as e:
            self.post("failed", (item.id, f"Spark not reachable: {e}"))
            self.post("spark_down", str(e))
            return
        except (GenerationFailed, ContractError, ValueError, OSError) as e:
            self.post("failed", (item.id, str(e)))
            return
        except Exception as e:  # noqa: BLE001 - one line in the GUI, never a dead worker
            self.post("failed", (item.id, f"{type(e).__name__}: {e}"))
            return
        item.clip = clip
        if item.request is not None and (item.after is not pred or (pred is not None and not pred.delivered)):
            # Re-chained while it was generating: what it continues is not what precedes it
            # any more. Generated again (the clip is in the cache).
            self.post("rechain", item.id)
            return
        if self.stay_in_place():
            motion = held_in_place(motion)
            timing["held"] = True
        delivered = not item.cancelled and self.procedural.deliver(item.epoch, motion, item.title)
        if delivered:
            item.delivered = True
            if clip is not None:
                self.sources[id(motion)] = clip
        self.post("fetched", (item.id, motion, timing, delivered))

    def _interrupt(self, lane: Lane, item: Item) -> None:
        """Generate a clip that continues the clip on air from a cut a safe distance ahead,
        and splice it in there. Raises like _process's fetches."""
        for _attempt in range(self.MAX_INTERRUPT_ATTEMPTS):
            player = self.procedural.player
            cur, pos = player.position() if player is not None else (None, 0.0)
            src = self.sources.get(id(cur.motion)) if cur is not None else None
            req, cut = item.request, None
            if src is not None and src.smooth_root_pos is not None and src.num_frames == cur.motion.num_frames:
                speed = player.speed if player is not None else 1.0
                safety = math.ceil(self.latency_s * src.fps * speed) + self.MARGIN_FRAMES
                cut = min(math.floor(pos) + 1 + safety, src.num_frames)
                n = min(self.history_frames, cut)
                history = contract.MotionWindow.from_clip(src, cut - n, n)
                room = contract.MAX_TOTAL_FRAMES - n
                req = dataclasses.replace(req, num_frames=min(req.num_frames, room)).chained(history)
            t0 = time.perf_counter()
            fetched = self._fetch(lane, req)
            motion, timing = fetched.motion, timing_from_fetched(fetched)
            timing["chained"] = cut is not None
            item.clip = fetched.clip
            if self.stay_in_place():
                motion = held_in_place(motion)
                timing["held"] = True
            if item.cancelled:
                self.post("fetched", (item.id, motion, timing, False))
                return
            if cut is None:
                # Nothing generated on air to continue (empty, a file, a v1 clip): it plays
                # next, after the current pass, with the queue behind it re-chained.
                ok, drained = (self.procedural.splice(item.epoch, motion, item.title, cur, cur.frames())
                               if cur is not None else (self.procedural.deliver(item.epoch, motion, item.title), []))
            else:
                ok, drained = self.procedural.splice(item.epoch, motion, item.title, cur, cut)
            if ok:
                item.delivered = True
                if item.clip is not None:
                    self.sources[id(motion)] = item.clip
                self.post("fetched", (item.id, motion, timing, True))
                self.post("spliced", (item.id, [id(c.motion) for c in drained], cut))
                return
            if item.epoch != self.procedural.epoch:
                self.post("fetched", (item.id, motion, timing, False))
                return
            # Late: playback reached the cut (or another clip went on air) while it was
            # generated. Raise the estimate and cut again, further on.
            self.latency_s = max(self.latency_s, time.perf_counter() - t0) * 1.25
        self.post("failed", (item.id, f"interrupt: playback kept overtaking the cut "
                                      f"({self.MAX_INTERRUPT_ATTEMPTS} tries)"))


class HealthPoller:
    """The Spark indicator: KimodoClient.health() every INTERVAL_S while `active` is
    set (the Prompt tab is showing), on its own thread. health() has its own 3 s
    timeout - longer than the 2.05 s Windows takes to report a refused localhost
    connect - so a stopped tunnel reads as "refused", not as a timeout."""

    INTERVAL_S = 5.0

    def __init__(self, get_client: Callable[[], KimodoClient], post: Callable[[str, object], None]) -> None:
        self.get_client = get_client
        self.post = post
        self.active = threading.Event()
        self._poke = threading.Event()
        threading.Thread(target=self._run, name="health", daemon=True).start()

    def poke(self) -> None:
        self._poke.set()

    def _run(self) -> None:
        while True:
            self.active.wait()
            client = self.get_client()
            try:
                self.post("health", (True, client.health(), client.base_url))
            except (SparkUnavailable, GenerationFailed) as e:
                self.post("health", (False, str(e), client.base_url))
            self._poke.wait(self.INTERVAL_S)
            self._poke.clear()


# ---- small reusable widgets -------------------------------------------------

class CollapsibleSection(ttk.Frame):
    """A LabelFrame-like section that can be expanded/collapsed by clicking
    its header. Used for Advanced, which is collapsed by default."""

    def __init__(self, parent: tk.Widget, title: str, *, start_expanded: bool = False) -> None:
        super().__init__(parent, style="Panel.TFrame")
        self._expanded = tk.BooleanVar(value=start_expanded)

        header = ttk.Frame(self, style="Panel.TFrame")
        header.pack(fill="x")
        self._toggle_btn = ttk.Label(
            header, text=self._arrow(), style="Header.TLabel", cursor="hand2", width=2,
        )
        self._toggle_btn.pack(side="left")
        title_lbl = ttk.Label(header, text=title, style="Header.TLabel", cursor="hand2")
        title_lbl.pack(side="left")
        for widget in (header, self._toggle_btn, title_lbl):
            widget.bind("<Button-1>", self._toggle)

        self.body = ttk.Frame(self, style="Panel.TFrame")
        if start_expanded:
            self.body.pack(fill="x", pady=(4, 0))

    def _arrow(self) -> str:
        return "▾" if self._expanded.get() else "▸"

    def _toggle(self, _event=None) -> None:
        self._expanded.set(not self._expanded.get())
        self._toggle_btn.configure(text=self._arrow())
        if self._expanded.get():
            self.body.pack(fill="x", pady=(4, 0))
        else:
            self.body.forget()


class LabeledSlider(ttk.Frame):
    """A titled 0..1-ish slider with a monospace live numeric readout,
    applying changes immediately via `on_change`."""

    def __init__(self, parent, label: str, *, from_: float, to: float, initial: float,
                 on_change, resolution: float = 0.01) -> None:
        super().__init__(parent, style="Panel.TFrame")
        self._on_change = on_change
        top = ttk.Frame(self, style="Panel.TFrame")
        top.pack(fill="x")
        ttk.Label(top, text=label, style="Body.TLabel").pack(side="left")
        self.value_lbl = ttk.Label(top, text=f"{initial:.2f}", style="Mono.TLabel", width=5, anchor="e")
        self.value_lbl.pack(side="right")

        self.var = tk.DoubleVar(value=initial)
        self.scale = ttk.Scale(
            self, from_=from_, to=to, orient="horizontal", variable=self.var,
            style="Accent.Horizontal.TScale", command=self._handle,
        )
        self.scale.pack(fill="x", pady=(2, 6))
        self._resolution = resolution

    def _handle(self, raw_value: str) -> None:
        value = round(float(raw_value) / self._resolution) * self._resolution
        self.value_lbl.configure(text=f"{value:.2f}")
        self._on_change(value)

    def set(self, value: float) -> None:
        self.var.set(value)
        self.value_lbl.configure(text=f"{value:.2f}")


def make_scrollable(parent: tk.Widget) -> ttk.Frame:
    """Wraps a vertically-scrolling Canvas+Scrollbar around a plain ttk.Frame and
    returns that inner frame - callers pack/grid their own widgets into it exactly as
    if it were unscrolled. Needed because Advanced, once expanded, can be taller than
    the window. The caller grids the returned frame's container at row 0."""
    container = ttk.Frame(parent, style="Panel.TFrame")
    container.grid(row=0, column=0, sticky="nsew")

    canvas = tk.Canvas(container, bg=BG_PANEL, highlightthickness=0)
    scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)

    inner = ttk.Frame(canvas, style="Panel.TFrame")
    inner_id = canvas.create_window((0, 0), window=inner, anchor="nw")

    def _sync_scrollregion(_event=None) -> None:
        canvas.configure(scrollregion=canvas.bbox("all"))

    def _sync_inner_width(event) -> None:
        canvas.itemconfig(inner_id, width=event.width)

    inner.bind("<Configure>", _sync_scrollregion)
    canvas.bind("<Configure>", _sync_inner_width)

    def _on_mousewheel(event) -> None:
        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _bind_wheel(_event) -> None:
        canvas.bind_all("<MouseWheel>", _on_mousewheel)

    def _unbind_wheel(_event) -> None:
        canvas.unbind_all("<MouseWheel>")

    canvas.bind("<Enter>", _bind_wheel)
    canvas.bind("<Leave>", _unbind_wheel)

    return inner


def sync_tree(tree: ttk.Treeview, rows: list[tuple[str, tuple, tuple]]) -> None:
    """Make the Treeview show exactly `rows` (iid, values, tags), in order, updating in
    place so the selection survives the 5 Hz refresh."""
    wanted = {iid for iid, _v, _t in rows}
    for iid in tree.get_children():
        if iid not in wanted:
            tree.delete(iid)
    for index, (iid, values, tags) in enumerate(rows):
        if tree.exists(iid):
            tree.item(iid, values=values, tags=tags)
            if tree.index(iid) != index:
                tree.move(iid, "", index)
        else:
            tree.insert("", index, iid=iid, values=values, tags=tags)


# ---- main application --------------------------------------------------------

class App:
    FPS_WINDOW = 30
    MIN_WIDTH = 900
    MIN_HEIGHT = 240
    INITIAL_WIDTH = 1150
    # Assumed until the first frame reveals the real capture aspect.
    DEFAULT_ASPECT = 16 / 9
    # Room left on screen for the title bar and taskbar when a tall (4:3) capture
    # would push the window past the bottom edge.
    SCREEN_MARGIN_PX = 80
    POLL_MS = 33
    # The Prompt tab's lists need more room than a 16:9 video fit leaves at the default
    # width (~470 px measured, one visible queue row). Its own height; Tracking refits.
    PROMPT_MIN_HEIGHT = 760
    PROMPT_REFRESH_EVERY = 6     # ticks: the Prompt tab's counters/progress at ~5 Hz

    def __init__(self) -> None:
        self.frame_queue: "queue.Queue[object]" = queue.Queue(maxsize=1)
        self.controller = PipelineController(self.frame_queue)
        install_cv2_patches(self.frame_queue, self.controller.stop_event)
        # Everything a background thread wants the UI to know arrives here.
        self.events: "queue.Queue[tuple[str, object]]" = queue.Queue()

        self.root = tk.Tk()
        self.root.title("Mocap Conductor")
        self.root.configure(bg=BG)
        # The HEIGHT is derived, not chosen: it is whatever makes the video pane the
        # capture's own shape at the current width (_fit_height_to_video), so a 4:3
        # camera gets a taller window than a 16:9 one and neither is letterboxed.
        # Only the width is the user's to drag; a free height would just bring the
        # bars back. The Prompt tab lives in the same window height.
        self.root.geometry(f"{self.INITIAL_WIDTH}x700")
        self.root.minsize(self.MIN_WIDTH, 1)
        self.root.resizable(True, False)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._setup_style()

        self._frame_times: deque[float] = deque(maxlen=self.FPS_WINDOW)
        self._capture_aspect: float | None = None
        # What the window was last fitted for, so a fit only runs when the capture
        # aspect or the window width actually changed.
        self._fitted_aspect: float | None = None
        self._fitted_width: int | None = None
        self._fit_pending: str | None = None
        self._last_frame = None  # redrawn when the pane resizes between frames
        self._photo_image: ImageTk.PhotoImage | None = None  # keep a reference alive
        self._skeleton_enabled = tk.BooleanVar(value=True)
        self._fps_enabled = tk.BooleanVar(value=True)
        self._dirty_while_running = False
        self._calibration_applied = False  # so one finished calibration writes the spinbox once
        self._tracking_busy = False        # a camera stop / restart is joining a thread
        self._prompt_busy = False          # a player restart / Stop playback is joining one
        self._closing = False
        self._tick = 0

        # ---- procedural lane --------------------------------------------------
        self._retargeter = Retargeter(load_soma77())
        self._lane = Lane(KimodoClient(DEFAULT_SPARK_URL, timeout=DEFAULT_SPARK_TIMEOUT_S),
                          ClipCache(DEFAULT_CACHE), self._retargeter)
        self._player_settings: dict = {}
        self.procedural = ProceduralLane(self._make_player)
        self.items: dict[int, Item] = {}
        self._next_item_id = 1
        self.queue_ids: list[int] = []     # waiting/generating/ready, in play order
        self.history_ids: list[int] = []   # newest first
        self.playing_id: int | None = None
        self._playing_since: float = 0.0
        self._playing_speed: float = DEFAULT_SPEED
        self._end_signalled = False        # loop off: present=0 sent after the last clip
        self._early_start: tuple | None = None   # a "started" event that overtook its "fetched"
        self._library: list[CacheEntry] = []
        self._library_loading = False
        # Read by threads (the worker, the player's on_start): plain floats/bools,
        # written only by the main thread.
        self._stay_in_place = False
        self._speed_now = DEFAULT_SPEED

        # Before the layout: showing a tab (which the layout does) pokes the health poller.
        self.worker = GenerationWorker(lambda: self._lane, self.procedural, self._post, lambda: self._stay_in_place)
        self.health = HealthPoller(lambda: self._lane.client, self._post)
        # The Sequencer sub-tab: the same player, cache and Lane as the Queue; the last one
        # used wins. default_loop gives the player back the Queue's Loop setting when the
        # sequence lets go of it (read on the Tk thread only).
        self.sequencer = SequencerLane(lambda: self._lane, self.procedural, self._post, hold=held_in_place,
                                       default_loop=lambda: bool(self.loop_var.get()))

        self._build_layout()
        set_skeleton_overlay_enabled(self._skeleton_enabled.get())

        # The procedural player runs from the start (both lanes side by side); it sends
        # nothing until a clip is queued.
        self._player_settings = self._collect_player_settings() or {}
        self._prompt_busy = True
        self._in_background("player-start", self.procedural.start, self._player_started)

        self.root.bind("<Configure>", self._on_root_configure)
        self.root.after_idle(self._fit_height_to_video)
        self.root.after(self.POLL_MS, self._poll)

    def _post(self, kind: str, payload: object = None) -> None:
        """Thread-safe: the only way a background thread talks to the UI."""
        self.events.put((kind, payload))

    def _in_background(self, name: str, fn: Callable[[], object], done: Callable[[object], None]) -> None:
        """Run a blocking call (thread joins, mostly) off the Tk thread; `done(result)`
        runs on the Tk thread afterwards."""
        def run() -> None:
            try:
                result = fn()
            except Exception as e:  # noqa: BLE001 - one line, never a traceback
                result = f"{type(e).__name__}: {e}"
            self._post("call", (done, result))
        threading.Thread(target=run, name=name, daemon=True).start()

    # ---- style --------------------------------------------------------

    def _setup_style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=BG_PANEL)
        style.configure("Body.TLabel", background=BG_PANEL, foreground=FG, font=FONT_UI)
        style.configure("Dim.TLabel", background=BG_PANEL, foreground=FG_DIM, font=FONT_UI)
        style.configure("Header.TLabel", background=BG_PANEL, foreground=FG, font=FONT_HEADER)
        style.configure("Mono.TLabel", background=BG_PANEL, foreground=ACCENT, font=FONT_MONO_BOLD)
        style.configure("Status.TLabel", background=BG, foreground=FG, font=FONT_MONO)
        style.configure(
            "TLabelframe", background=BG_PANEL, foreground=FG, bordercolor=BORDER,
        )
        style.configure(
            "TLabelframe.Label", background=BG_PANEL, foreground=FG, font=FONT_HEADER,
        )
        style.configure(
            "TButton", background=BG_INPUT, foreground=FG, bordercolor=BORDER,
            focusthickness=0, padding=6, font=FONT_UI,
        )
        style.map("TButton", background=[("active", BORDER), ("disabled", BG_PANEL)],
                  foreground=[("disabled", FG_DIM)])
        style.configure("Small.TButton", padding=(6, 2))
        style.configure(
            "Accent.TButton", background=ACCENT_DIM, foreground=ACCENT, padding=6, font=FONT_HEADER,
        )
        style.map("Accent.TButton", background=[("active", ACCENT), ("disabled", BG_PANEL)],
                  foreground=[("active", BG), ("disabled", FG_DIM)])
        style.configure(
            "TEntry", fieldbackground=BG_INPUT, foreground=FG, insertcolor=FG, bordercolor=BORDER,
        )
        style.map("TEntry", fieldbackground=[("disabled", BG_PANEL)], foreground=[("disabled", FG_DIM)])
        style.configure(
            "TSpinbox", fieldbackground=BG_INPUT, foreground=FG, insertcolor=FG,
            bordercolor=BORDER, arrowcolor=FG,
        )
        style.configure("TCheckbutton", background=BG_PANEL, foreground=FG, font=FONT_UI)
        style.map("TCheckbutton", background=[("active", BG_PANEL)])
        style.configure(
            "Accent.Horizontal.TScale", background=BG_PANEL, troughcolor=BG_INPUT,
        )
        style.configure(
            "Vertical.TScrollbar", background=BG_INPUT, troughcolor=BG_PANEL,
            bordercolor=BORDER, arrowcolor=FG, relief="flat",
        )
        style.map("Vertical.TScrollbar", background=[("active", BORDER)])
        style.configure(
            "Horizontal.TScrollbar", background=BG_INPUT, troughcolor=BG_PANEL,
            bordercolor=BORDER, arrowcolor=FG, relief="flat",
        )
        style.map("Horizontal.TScrollbar", background=[("active", BORDER)])
        style.configure("TNotebook", background=BG, bordercolor=BORDER, tabmargins=(0, 0, 0, 0))
        style.configure("TNotebook.Tab", background=BG_INPUT, foreground=FG_DIM, padding=(14, 5),
                        font=FONT_HEADER, bordercolor=BORDER)
        style.map("TNotebook.Tab", background=[("selected", BG_PANEL), ("disabled", BG)],
                  foreground=[("selected", ACCENT), ("disabled", BORDER)])
        style.configure("Treeview", background=BG_INPUT, fieldbackground=BG_INPUT, foreground=FG,
                        bordercolor=BORDER, font=FONT_UI, rowheight=20)
        style.map("Treeview", background=[("selected", BORDER)], foreground=[("selected", FG)])
        style.configure("Treeview.Heading", background=BG_PANEL, foreground=FG_DIM, font=FONT_HEADER,
                        bordercolor=BORDER, relief="flat")
        style.configure("Pass.Horizontal.TProgressbar", troughcolor=BG_INPUT, background=ACCENT,
                        bordercolor=BORDER, lightcolor=ACCENT, darkcolor=ACCENT)

    # ---- layout --------------------------------------------------------

    def _build_layout(self) -> None:
        root_frame = ttk.Frame(self.root, style="TFrame")
        root_frame.pack(fill="both", expand=True, padx=10, pady=10)
        self._root_frame = root_frame

        # The status report: one row per lane, always visible whatever the tab. Both lanes
        # may send at once (each to its own Live Link subjects); each row's button mutes
        # that lane without stopping it.
        status = tk.Frame(root_frame, bg=BG)
        status.pack(side="bottom", fill="x", pady=(6, 0))
        status.columnconfigure(1, weight=1)
        self.status_rows: dict[str, tuple[tk.Label, ttk.Button]] = {}
        self._status_texts: dict[str, tuple] = {}
        for row, (lane, title) in enumerate(((TRACKING, "Live tracking"), (PROMPT, "Procedural"))):
            tk.Label(status, text=title, bg=BG, fg=FG, font=FONT_MONO_BOLD, width=14,
                     anchor="w").grid(row=row, column=0, sticky="w")
            text = tk.Label(status, text="", bg=BG, fg=FG_DIM, font=FONT_MONO_BOLD, anchor="w")
            text.grid(row=row, column=1, sticky="ew")
            button = ttk.Button(status, text="Stop sending", width=15,
                                command=lambda lane=lane: self._on_toggle_sending(lane))
            button.grid(row=row, column=2, sticky="e", padx=(6, 0), pady=1)
            self.status_rows[lane] = (text, button)

        self.notebook = ttk.Notebook(root_frame)
        self.notebook.pack(fill="both", expand=True)
        self.tracking_tab = ttk.Frame(self.notebook, style="TFrame")
        self.prompt_tab = ttk.Frame(self.notebook, style="TFrame")
        self.notebook.add(self.tracking_tab, text="  Tracking  ")
        self.notebook.add(self.prompt_tab, text="  Prompt  ")
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        tab = self.tracking_tab
        tab.columnconfigure(0, weight=3)
        tab.columnconfigure(1, weight=2)
        tab.rowconfigure(0, weight=1)
        self._build_video_pane(tab)
        self._build_controls_pane(tab)

        self._build_prompt_subtabs(self.prompt_tab)

    def _build_prompt_subtabs(self, tab: ttk.Frame) -> None:
        """Two views of the one procedural player: Queue (prompts play as they arrive, the
        original Prompt tab) and Sequencer (a timeline of prompts, gui_sequencer.py,
        2026-12-09). Like the main tabs, showing one starts or stops nothing."""
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        nb = ttk.Notebook(tab)
        nb.grid(row=0, column=0, sticky="nsew", pady=(6, 0))
        self.queue_tab = ttk.Frame(nb, style="TFrame")
        self.sequencer_tab = ttk.Frame(nb, style="TFrame")
        nb.add(self.queue_tab, text="  Queue  ")
        nb.add(self.sequencer_tab, text="  Sequencer  ")
        self.prompt_notebook = nb
        self._build_prompt_tab(self.queue_tab)
        theme = dict(bg=BG, panel=BG_PANEL, input=BG_INPUT, fg=FG, dim=FG_DIM, accent=ACCENT,
                     accent_dim=ACCENT_DIM, warn=WARN, error=ERROR, border=BORDER, font_ui=FONT_UI,
                     font_mono=FONT_MONO, font_mono_bold=FONT_MONO_BOLD, font_header=FONT_HEADER)
        self.seq_view = SequencerView(self.sequencer_tab, self.sequencer, theme, collapsible=CollapsibleSection,
                                      on_play=self._on_seq_play, on_stop=self._on_seq_stop)
        nb.bind("<<NotebookTabChanged>>", lambda _e: self._on_prompt_subtab())

    def _sequencer_shown(self) -> bool:
        return (not self._tracking_tab_shown()
                and self.prompt_notebook.select() == str(self.sequencer_tab))

    def _on_prompt_subtab(self) -> None:
        if self._closing or self._tracking_tab_shown():
            return
        if self._sequencer_shown():
            self.seq_view.refresh(force=True)
            self.seq_view.prompt_entry.focus_set()
        else:
            self.prompt_entry.focus_set()
            self._refresh_prompt_views()

    def _build_video_pane(self, parent: tk.Widget) -> None:
        left = ttk.Frame(parent, style="Panel.TFrame")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=(10, 0))
        self._video_pane = left  # its rows around the canvas are the fit's overhead

        display_row = ttk.Frame(left, style="Panel.TFrame")
        display_row.pack(fill="x", padx=8, pady=(8, 0))
        # Camera first: it decides what the pane below shows at all. Changing it
        # needs a restart, like every other constructor parameter.
        ttk.Label(display_row, text="Camera", style="Body.TLabel").pack(side="left")
        self.camera_index_var = tk.IntVar(value=0)
        ttk.Spinbox(display_row, from_=0, to=9, width=3, textvariable=self.camera_index_var,
                    command=self._mark_restart_dirty).pack(side="left", padx=(6, 16))
        self.camera_index_var.trace_add("write", lambda *_: self._mark_restart_dirty())
        ttk.Checkbutton(
            display_row, text="Debug overlay", variable=self._skeleton_enabled,
            command=lambda: set_skeleton_overlay_enabled(self._skeleton_enabled.get()),
        ).pack(side="left")
        ttk.Checkbutton(
            display_row, text="Show FPS", variable=self._fps_enabled,
        ).pack(side="left", padx=(12, 0))

        # height=1: the canvas takes its height from the window (expand), never the
        # other way round. With Tk's default requested height, a short 16:9 window
        # would squeeze the status row below it out of view instead.
        self.canvas = tk.Canvas(left, bg=BG_INPUT, highlightthickness=0, height=1)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=8)
        self._placeholder_text_id = self.canvas.create_text(
            0, 0, text="NO SIGNAL", fill=FG_DIM, font=("Segoe UI", 14), anchor="center",
        )
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        status_row = ttk.Frame(left, style="Panel.TFrame")
        status_row.pack(fill="x", padx=8, pady=(0, 8))
        self.status_var = tk.StringVar(value="stopped")
        ttk.Label(status_row, textvariable=self.status_var, style="Body.TLabel").pack(side="left")
        self.fps_var = tk.StringVar(value="")
        ttk.Label(status_row, textvariable=self.fps_var, style="Mono.TLabel").pack(side="right")
        # Tracking status next to the FPS - the same POSE/FACE state the debug overlay
        # burns into the frame, readable here even with the overlay text tiny or off.
        self.tracking_lbls: dict[str, ttk.Label] = {}
        for key in ("face", "pose"):  # packed right-to-left: reads POSE  FACE  fps
            lbl = ttk.Label(status_row, text="", style="Mono.TLabel")
            lbl.pack(side="right", padx=(0, 12))
            self.tracking_lbls[key] = lbl

    def _on_canvas_resize(self, event) -> None:
        self.canvas.coords(self._placeholder_text_id, event.width // 2, event.height // 2)
        # Redraw at the new size straight away: an image scaled for a larger pane
        # would otherwise overhang the edges - i.e. be cropped - until the next frame.
        if self._last_frame is not None:
            self._render_frame(self._last_frame)

    # ---- window height follows the capture aspect ----------------------------

    def _tracking_tab_shown(self) -> bool:
        return self.notebook.select() == str(self.tracking_tab)

    def _on_root_configure(self, event) -> None:
        # Configure fires for every child widget too, and for the height changes the
        # fit itself makes; only a new WIDTH (a user drag) needs a refit.
        if event.widget is self.root and event.width != self._fitted_width:
            self._schedule_fit()

    def _schedule_fit(self) -> None:
        # Debounced: a drag delivers a burst of Configure events.
        if self._fit_pending is not None:
            self.root.after_cancel(self._fit_pending)
        self._fit_pending = self.root.after(60, self._fit_height_to_video)

    def _fit_height_to_video(self, passes_left: int = 8) -> None:
        """Resize the window so the video pane has exactly the capture's aspect at
        the current width: no letterbox bars, and nothing cropped, since the frame
        is still only ever scaled to fit (_render_frame).

        Window height = the pane height the aspect asks for + everything stacked
        around the pane (tab header, lane strip, option rows, status row, padding).
        That overhead is taken from Tk's REQUESTED sizes, which don't depend on the
        current window size, plus the notebook's tab header, which is constant once
        laid out. Measuring it as window height - pane height instead oscillated:
        straight after a geometry change the window reports its new height while the
        pane still reports the old one. The pane WIDTH is measured, since how the
        width splits between the video and controls columns is grid's call; it only
        moves when the window is narrowed here, which is re-checked on the next pass.
        If the fitted window would run off the bottom of the screen (4:3 at a wide
        window), it gets narrower instead - the image shrinks, it never crops.

        Only while the Tracking tab shows: the Prompt tab keeps the window as it is,
        and the canvas's size is meaningless while it is unmapped."""
        if self._fit_pending is not None:
            self.root.after_cancel(self._fit_pending)
        self._fit_pending = None
        if not self._tracking_tab_shown():
            return
        aspect = self._capture_aspect or self.DEFAULT_ASPECT
        self._fitted_aspect = aspect
        self.root.update_idletasks()  # requested sizes are computed at idle
        pane_w = self.canvas.winfo_width()
        win_w, win_h = self.root.winfo_width(), self.root.winfo_height()
        tab_header = self.notebook.winfo_height() - self.tracking_tab.winfo_height()
        if pane_w <= 1 or tab_header <= 0:  # not laid out yet
            self._fit_pending = self.root.after(30, self._fit_height_to_video)
            return

        overhead = (self.root.winfo_reqheight() - self.notebook.winfo_reqheight() + tab_header
                    + self._video_pane.winfo_reqheight() - self.canvas.winfo_reqheight()
                    + 10)  # the video pane's top padding inside the tab
        max_h = self.root.winfo_screenheight() - self.SCREEN_MARGIN_PX
        new_w, new_h = win_w, overhead + round(pane_w / aspect)
        if new_h > max_h and win_w > self.MIN_WIDTH:
            # Narrow by what the excess height costs in pane width. Only part of a
            # window-width change reaches the pane, so this undershoots; the next
            # pass measures again and tightens it.
            new_w = max(self.MIN_WIDTH, win_w - round((new_h - max_h) * aspect))
        new_h = max(self.MIN_HEIGHT, min(new_h, max_h))

        self._fitted_width = new_w
        if (new_w, new_h) != (win_w, win_h):
            self.root.geometry(f"{new_w}x{new_h}")
            if new_w != win_w and passes_left > 0:
                # Narrowed: the pane width this fit assumed is now stale. Re-check
                # once Tk has laid out the new width.
                self._fit_pending = self.root.after(30, lambda: self._fit_height_to_video(passes_left - 1))

    def _fit_prompt_height(self) -> None:
        self.root.update_idletasks()
        max_h = self.root.winfo_screenheight() - self.SCREEN_MARGIN_PX
        want = min(max(self.root.winfo_height(), self.PROMPT_MIN_HEIGHT), max_h)
        if want != self.root.winfo_height():
            self.root.geometry(f"{self.root.winfo_width()}x{want}")

    def _build_controls_pane(self, parent: tk.Widget) -> None:
        right = ttk.Frame(parent, style="Panel.TFrame")
        right.grid(row=0, column=1, sticky="nsew", pady=(10, 0))
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        # Group content (in particular Advanced, once expanded) can be taller
        # than the window - scroll that area, but keep Start/Stop/Apply&Restart
        # pinned below it, always reachable regardless of scroll position.
        scroll_body = make_scrollable(right)

        self._build_smoothing_group(scroll_body)
        self._build_calibration_group(scroll_body)
        self._build_root_group(scroll_body)
        self._build_advanced_group(scroll_body)

        bottom = ttk.Frame(right, style="Panel.TFrame")
        bottom.grid(row=1, column=0, sticky="ew")

        run_row = ttk.Frame(bottom, style="Panel.TFrame")
        run_row.pack(fill="x", padx=8, pady=12)
        self.start_btn = ttk.Button(run_row, text="Start", style="Accent.TButton", command=self._on_start)
        self.start_btn.pack(side="left", fill="x", expand=True)
        self.stop_btn = ttk.Button(run_row, text="Stop", command=self._on_stop, state="disabled")
        self.stop_btn.pack(side="left", fill="x", expand=True, padx=(6, 0))

        self.apply_restart_btn = ttk.Button(
            bottom, text="Apply & Restart", command=self._on_apply_restart, state="disabled",
        )
        self.apply_restart_btn.pack(fill="x", padx=8, pady=(0, 4))
        self.dirty_lbl = ttk.Label(bottom, text="", style="Dim.TLabel")
        self.dirty_lbl.pack(fill="x", padx=8, pady=(0, 8))

    def _build_smoothing_group(self, parent: tk.Widget) -> None:
        group = ttk.LabelFrame(parent, text="Smoothing")
        group.pack(fill="x", padx=8, pady=(8, 4))
        body = ttk.Frame(group, style="Panel.TFrame")
        body.pack(fill="x", padx=8, pady=8)

        # The sliders show SMOOTHING - 0 = raw, higher = smoother - and send the
        # smoothers their EMA alpha, which runs the other way (1 = raw). Stops at
        # SMOOTHING_MAX: alpha 0 would freeze the channel on its first value forever.
        ttk.Label(body, text="0 = raw, higher = smoother but laggier", style="Dim.TLabel").pack(
            fill="x", pady=(0, 4))
        self.face_alpha_slider = LabeledSlider(
            body, "Face", from_=0.0, to=SMOOTHING_MAX, initial=0.5, on_change=self._set_face_alpha,
        )
        self.face_alpha_slider.pack(fill="x")

        # Pose alpha also smooths both hands - PoseSmoother keys purely by
        # bone name and merges body + left hand + right hand into one call,
        # so there is no separate hand-smoothing knob to expose. It also
        # smooths the face channel's head rotation (conductor slaves it).
        self.pose_alpha_slider = LabeledSlider(
            body, "Pose & Hands", from_=0.0, to=SMOOTHING_MAX, initial=0.5, on_change=self._set_pose_alpha,
        )
        self.pose_alpha_slider.pack(fill="x")

    def _build_calibration_group(self, parent: tk.Widget) -> None:
        group = ttk.LabelFrame(parent, text="Calibration")
        group.pack(fill="x", padx=8, pady=4)
        body = ttk.Frame(group, style="Panel.TFrame")
        body.pack(fill="x", padx=8, pady=8)

        # The button first: it is what gets used, the offset is its readout / override.
        self.calibrate_btn = ttk.Button(body, text="Calibrate upright", command=self._on_calibrate)
        self.calibrate_btn.pack(fill="x")

        row = ttk.Frame(body, style="Panel.TFrame")
        row.pack(fill="x", pady=(8, 0))
        ttk.Label(row, text="Torso lean offset (deg)", style="Body.TLabel").pack(side="left")
        self.torso_lean_var = tk.DoubleVar(value=0.0)
        spin = ttk.Spinbox(
            row, from_=-45.0, to=45.0, increment=0.5, width=6, textvariable=self.torso_lean_var,
            command=self._on_torso_lean_changed,
        )
        spin.pack(side="right")
        spin.bind("<Return>", lambda _e: self._on_torso_lean_changed())
        spin.bind("<FocusOut>", lambda _e: self._on_torso_lean_changed())

    def _build_root_group(self, parent: tk.Widget) -> None:
        """Root translation: whether the character walks around when you do, and
        how. Every control here is live (no restart): each one just sets an
        attribute on the running solver, which reads it on the next frame."""
        group = ttk.LabelFrame(parent, text="Root translation")
        group.pack(fill="x", padx=8, pady=4)
        body = ttk.Frame(group, style="Panel.TFrame")
        body.pack(fill="x", padx=8, pady=8)

        # On/off: off keeps the character on the spot, as before root translation.
        self.root_translation_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(body, text="Follow me around the room (default on)",
                        variable=self.root_translation_var,
                        command=self._on_root_settings_changed).pack(anchor="w")
        # Ground lock: keeps the lower foot on the floor (pelvis height follows the
        # feet). Off = the pelvis sits at a fixed height, so a crouch lifts the feet.
        self.ground_lock_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(body, text="Ground lock: feet stay on the floor (default on)",
                        variable=self.ground_lock_var,
                        command=self._on_root_settings_changed).pack(anchor="w")

        # Gain: 1 = as measured, 0 = no travel, 2 = twice as far as you walk.
        self.root_gain_slider = LabeledSlider(
            body, "Travel gain", from_=0.0, to=2.0, initial=1.0,
            on_change=lambda _v: self._on_root_settings_changed(),
        )
        self.root_gain_slider.pack(fill="x", pady=(6, 0))

        # Camera field of view. The distance to the camera is worked out from how
        # big you look, so a wrong FOV scales the depth: if walking toward the camera
        # moves the character too little, try a smaller FOV, too much, a larger one.
        row = ttk.Frame(body, style="Panel.TFrame")
        row.pack(fill="x")
        ttk.Label(row, text="Camera FOV, horizontal (deg)", style="Body.TLabel").pack(side="left")
        self.camera_fov_var = tk.DoubleVar(value=ROOT_DEFAULT_FOV_DEG)
        spin = ttk.Spinbox(row, from_=30.0, to=150.0, increment=1.0, width=6,
                           textvariable=self.camera_fov_var, command=self._on_root_settings_changed)
        spin.pack(side="right")
        spin.bind("<Return>", lambda _e: self._on_root_settings_changed())
        spin.bind("<FocusOut>", lambda _e: self._on_root_settings_changed())

        # Re-centre: where you stand now becomes the middle of the stage. ("Calibrate
        # upright" does this too, averaged over its 30 frames.)
        ttk.Button(body, text="Re-centre here", command=self._on_recentre_root).pack(fill="x", pady=(8, 0))

    def _root_settings(self) -> dict | None:
        """The panel's current values, as the params keys _run() reads. None while a
        field holds something that is not a number (mid-typing)."""
        try:
            fov = float(self.camera_fov_var.get())
        except (tk.TclError, ValueError):
            return None
        return dict(
            root_translation=bool(self.root_translation_var.get()),
            ground_lock=bool(self.ground_lock_var.get()),
            root_gain=float(self.root_gain_slider.var.get()),
            # Clamp: at 0 or 180 deg the camera maths divides by zero / infinity.
            camera_fov_deg=min(max(fov, 10.0), 170.0),
        )

    def _on_root_settings_changed(self) -> None:
        settings = self._root_settings()
        if settings is None or self.controller.conductor is None:
            return  # not running: the values are picked up at the next Start
        solver = self.controller.conductor.pose_solver
        solver.root_translation = settings["root_translation"]
        solver.ground_lock = settings["ground_lock"]
        solver.root_gain = settings["root_gain"]
        solver.camera_fov_deg = settings["camera_fov_deg"]

    def _on_recentre_root(self) -> None:
        if self.controller.conductor is None:
            messagebox.showinfo("Re-centre", "Start the pipeline first.")
            return
        self.controller.conductor.pose_solver.recentre_root()

    def _build_advanced_group(self, parent: tk.Widget) -> None:
        section = CollapsibleSection(parent, "Advanced", start_expanded=False)
        section.pack(fill="x", padx=8, pady=4)
        body = section.body

        # --- resolution ---
        res_row = ttk.Frame(body, style="Panel.TFrame")
        res_row.pack(fill="x", pady=(4, 8))
        ttk.Label(res_row, text="Width", style="Dim.TLabel").pack(side="left")
        self.camera_width_var = tk.StringVar(value="")
        ttk.Entry(res_row, textvariable=self.camera_width_var, width=6).pack(side="left", padx=(4, 10))
        ttk.Label(res_row, text="Height", style="Dim.TLabel").pack(side="left")
        self.camera_height_var = tk.StringVar(value="")
        ttk.Entry(res_row, textvariable=self.camera_height_var, width=6).pack(side="left", padx=(4, 0))
        for var in (self.camera_width_var, self.camera_height_var):
            var.trace_add("write", lambda *_: self._mark_restart_dirty())

        # --- model paths ---
        self.holistic_model_var = tk.StringVar(value=DEFAULT_HOLISTIC_MODEL)
        # self.head_pose_model_var = tk.StringVar(value=DEFAULT_HEAD_POSE_MODEL)  # disabled - see CLAUDE.md
        self._add_labeled_entry(body, "Holistic model", self.holistic_model_var)
        # self._add_labeled_entry(body, "Head-pose model", self.head_pose_model_var)

        # --- network: shared by BOTH lanes (they send to the same receivers) ---
        ttk.Label(body, text="Targets (both lanes)", style="Header.TLabel").pack(
            fill="x", pady=(8, 2), anchor="w",
        )
        self.face_ip_var = tk.StringVar(value="127.0.0.1")
        self.face_port_var = tk.IntVar(value=LIVE_LINK_FACE_PORT)
        self.pose_ip_var = tk.StringVar(value="127.0.0.1")
        self.pose_port_var = tk.IntVar(value=POSE_OSC_PORT)
        self._add_labeled_entry(body, "Face IP", self.face_ip_var)
        self._add_labeled_entry(body, "Face port", self.face_port_var)
        self._add_labeled_entry(body, "Pose IP", self.pose_ip_var)
        self._add_labeled_entry(body, "Pose port", self.pose_port_var)

        # --- detection thresholds ---
        ttk.Label(body, text="Detection thresholds", style="Header.TLabel").pack(
            fill="x", pady=(8, 2), anchor="w",
        )
        self.h_min_face_detection_var = tk.DoubleVar(value=0.5)
        self.h_min_face_landmarks_var = tk.DoubleVar(value=0.5)
        self.h_min_pose_detection_var = tk.DoubleVar(value=0.5)
        self.h_min_pose_landmarks_var = tk.DoubleVar(value=0.5)
        self.h_min_hand_landmarks_var = tk.DoubleVar(value=0.5)
        # Head-pose thresholds disabled with head_pose_capture - see CLAUDE.md.
        # self.hp_min_face_detection_var = tk.DoubleVar(value=0.5)
        # self.hp_min_face_presence_var = tk.DoubleVar(value=0.5)
        # self.hp_min_tracking_var = tk.DoubleVar(value=0.5)
        for label, var in (
            ("Holistic: face detect", self.h_min_face_detection_var),
            ("Holistic: face landmarks", self.h_min_face_landmarks_var),
            ("Holistic: pose detect", self.h_min_pose_detection_var),
            ("Holistic: pose landmarks", self.h_min_pose_landmarks_var),
            ("Holistic: hand landmarks", self.h_min_hand_landmarks_var),
            # ("Head pose: face detect", self.hp_min_face_detection_var),
            # ("Head pose: face presence", self.hp_min_face_presence_var),
            # ("Head pose: tracking", self.hp_min_tracking_var),
        ):
            self._add_threshold_spinbox(body, label, var)

    def _add_labeled_entry(self, parent: tk.Widget, label: str, var) -> None:
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label, style="Dim.TLabel").pack(side="left")
        ttk.Entry(row, textvariable=var, width=16).pack(side="right")
        var.trace_add("write", lambda *_: self._mark_restart_dirty())

    def _add_threshold_spinbox(self, parent: tk.Widget, label: str, var: tk.DoubleVar) -> None:
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x", pady=1)
        ttk.Label(row, text=label, style="Dim.TLabel").pack(side="left")
        ttk.Spinbox(
            row, from_=0.0, to=1.0, increment=0.05, width=6, textvariable=var,
            command=self._mark_restart_dirty,
        ).pack(side="right")
        var.trace_add("write", lambda *_: self._mark_restart_dirty())

    # ---- Prompt tab layout --------------------------------------------------

    def _build_prompt_tab(self, tab: ttk.Frame) -> None:
        tab.columnconfigure(0, weight=3)
        tab.columnconfigure(1, weight=2)
        tab.rowconfigure(0, weight=1)

        left = ttk.Frame(tab, style="Panel.TFrame")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=(10, 0))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(3, weight=3)
        left.rowconfigure(5, weight=2)

        # -- the prompt --
        entry_row = ttk.Frame(left, style="Panel.TFrame")
        entry_row.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 0))
        self.prompt_var = tk.StringVar()
        entry = ttk.Entry(entry_row, textvariable=self.prompt_var, font=("Segoe UI", 11))
        entry.pack(side="left", fill="x", expand=True, ipady=3)
        entry.bind("<Return>", lambda _e: self._on_submit_prompt())
        self.prompt_entry = entry
        entry.bind("<Shift-Return>", lambda _e: self._on_interrupt_prompt())
        self.generate_btn = ttk.Button(entry_row, text="Generate", style="Accent.TButton",
                                       command=self._on_submit_prompt)
        self.generate_btn.pack(side="left", padx=(6, 0))
        self.interrupt_btn = ttk.Button(entry_row, text="Interrupt ⇥", command=self._on_interrupt_prompt)
        self.interrupt_btn.pack(side="left", padx=(6, 0))
        self.prompt_msg = ttk.Label(left, text="seamless: each prompt continues the one before it · "
                                               "Shift+Enter interrupts · /s 25  /t 4  /seed 7  /seed random",
                                    style="Dim.TLabel")
        self.prompt_msg.grid(row=1, column=0, sticky="ew", padx=8, pady=(2, 6))

        # -- now playing: the one thing that must stand out --
        card = tk.Frame(left, bg=BG_INPUT, highlightthickness=2, highlightbackground=BORDER)
        card.grid(row=2, column=0, sticky="ew", padx=8, pady=(0, 8))
        self.np_card = card
        top = tk.Frame(card, bg=BG_INPUT)
        top.pack(fill="x", padx=8, pady=(6, 0))
        self.np_badge = tk.Label(top, text="", font=FONT_MONO_BOLD, padx=6)
        self.np_badge.pack(side="left")
        self.np_pass = tk.Label(top, text="", bg=BG_INPUT, fg=FG_DIM, font=FONT_MONO)
        self.np_pass.pack(side="right")
        self.np_title = tk.Label(card, text="", bg=BG_INPUT, fg=FG, font=FONT_TITLE, anchor="w",
                                 justify="left", wraplength=560)
        self.np_title.pack(fill="x", padx=8, pady=(4, 0))
        self.np_details = tk.Label(card, text="", bg=BG_INPUT, fg=FG_DIM, font=FONT_UI, anchor="w")
        self.np_details.pack(fill="x", padx=8)
        self.np_progress = ttk.Progressbar(card, style="Pass.Horizontal.TProgressbar", maximum=1000)
        self.np_progress.pack(fill="x", padx=8, pady=(4, 8))

        # -- queue --
        self.queue_tree = self._make_item_tree(left, row=3, title="Queue (play order)", height=5)
        qbtns = ttk.Frame(left, style="Panel.TFrame")
        qbtns.grid(row=4, column=0, sticky="ew", padx=8, pady=(2, 6))
        for text, cmd in (("▲", lambda: self._on_move(-1)), ("▼", lambda: self._on_move(1)),
                          ("Remove", self._on_remove), ("Clear", self._on_clear_queue)):
            ttk.Button(qbtns, text=text, style="Small.TButton", command=cmd).pack(side="left", padx=(0, 4))
        self.stop_play_btn = ttk.Button(qbtns, text="■ Stop playback", style="Small.TButton",
                                        command=self._on_stop_playback)
        self.stop_play_btn.pack(side="right")
        self.next_btn = ttk.Button(qbtns, text="Next ▶▶", style="Small.TButton", command=self._on_next)
        self.next_btn.pack(side="right", padx=(0, 4))

        # -- history --
        self.history_tree = self._make_item_tree(left, row=5, title="History (this session)", height=4)
        self.history_tree.bind("<Double-1>", lambda _e: self._on_replay())
        hbtns = ttk.Frame(left, style="Panel.TFrame")
        hbtns.grid(row=6, column=0, sticky="ew", padx=8, pady=(2, 8))
        ttk.Button(hbtns, text="Replay", style="Small.TButton", command=self._on_replay).pack(side="left")

        # -- right: settings, Spark, library --
        right = ttk.Frame(tab, style="Panel.TFrame")
        right.grid(row=0, column=1, sticky="nsew", pady=(10, 0))
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        body = make_scrollable(right)
        self._build_spark_indicator(body)
        self._build_generation_group(body)
        self._build_playback_group(body)
        self._build_library_group(body)
        self._build_prompt_advanced(body)

        for tree in (self.queue_tree, self.history_tree):
            tree.tag_configure(PLAYING, foreground=ACCENT)
            tree.tag_configure(READY, foreground=FG)
            tree.tag_configure(GENERATING, foreground=WARN)
            tree.tag_configure(WAITING, foreground=FG_DIM)
            tree.tag_configure(FAILED, foreground=ERROR)
            tree.tag_configure(PLAYED, foreground=FG_DIM)
            tree.tag_configure(NOT_PLAYED, foreground=FG_DIM)
            tree.tag_configure(CANCELLED, foreground=FG_DIM)
        self._render_now_playing()

    def _make_item_tree(self, parent: tk.Widget, row: int, title: str, height: int) -> ttk.Treeview:
        frame = ttk.Frame(parent, style="Panel.TFrame")
        frame.grid(row=row, column=0, sticky="nsew", padx=8)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)
        ttk.Label(frame, text=title, style="Header.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 2))
        tree = ttk.Treeview(frame, columns=("state", "prompt", "params", "time"), show="headings",
                            height=height, selectmode="browse")
        for col, text, width, stretch in (("state", "", 92, False), ("prompt", "prompt", 220, True),
                                          ("params", "seed · length · steps", 130, False),
                                          ("time", "generation time", 190, False)):
            tree.heading(col, text=text, anchor="w")
            tree.column(col, width=width, stretch=stretch, anchor="w")
        tree.grid(row=1, column=0, sticky="nsew")
        sb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        sb.grid(row=1, column=1, sticky="ns")
        tree.configure(yscrollcommand=sb.set)
        return tree

    def _build_spark_indicator(self, parent: tk.Widget) -> None:
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x", padx=8, pady=(10, 4))
        self.spark_dot = tk.Canvas(row, width=12, height=12, bg=BG_PANEL, highlightthickness=0)
        self.spark_dot.pack(side="left", padx=(0, 6))
        self._spark_oval = self.spark_dot.create_oval(1, 1, 11, 11, fill=FG_DIM, outline="")
        self.spark_lbl = ttk.Label(row, text="Spark: not checked yet", style="Body.TLabel", wraplength=330)
        self.spark_lbl.pack(side="left", fill="x", expand=True)

    def _spin_row(self, parent: tk.Widget, label: str, var, default_text: str, *, from_: float, to: float,
                  increment: float, width: int = 7) -> ttk.Spinbox:
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label, style="Body.TLabel").pack(side="left")
        ttk.Label(row, text=default_text, style="Dim.TLabel").pack(side="right", padx=(6, 0))
        spin = ttk.Spinbox(row, from_=from_, to=to, increment=increment, width=width, textvariable=var)
        spin.pack(side="right")
        return spin

    def _build_generation_group(self, parent: tk.Widget) -> None:
        group = ttk.LabelFrame(parent, text="Generation (next prompt)")
        group.pack(fill="x", padx=8, pady=4)
        body = ttk.Frame(group, style="Panel.TFrame")
        body.pack(fill="x", padx=8, pady=8)
        self.seconds_var = tk.DoubleVar(value=contract.DEFAULT_SECONDS)
        self._spin_row(body, "Length (s)", self.seconds_var,
                       f"default {contract.DEFAULT_SECONDS:g}, max {contract.MAX_SECONDS:g}",
                       from_=0.5, to=contract.MAX_SECONDS, increment=0.5)
        self.steps_var = tk.IntVar(value=contract.DEFAULT_STEPS)
        self._spin_row(body, "Denoising steps", self.steps_var, f"default {contract.DEFAULT_STEPS}",
                       from_=1, to=1000, increment=1)
        seed_row = ttk.Frame(body, style="Panel.TFrame")
        seed_row.pack(fill="x", pady=2)
        ttk.Label(seed_row, text="Seed", style="Body.TLabel").pack(side="left")
        ttk.Label(seed_row, text=f"default {DEFAULT_SEED}", style="Dim.TLabel").pack(side="right", padx=(6, 0))
        self.seed_random_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(seed_row, text="random", variable=self.seed_random_var,
                        command=self._on_seed_random).pack(side="right", padx=(6, 0))
        self.seed_var = tk.StringVar(value=str(DEFAULT_SEED))
        self.seed_entry = ttk.Entry(seed_row, textvariable=self.seed_var, width=9)
        self.seed_entry.pack(side="right")
        ttk.Label(body, text="a fixed seed makes a repeated prompt a cache hit", style="Dim.TLabel").pack(
            fill="x", pady=(2, 0))

    def _build_playback_group(self, parent: tk.Widget) -> None:
        group = ttk.LabelFrame(parent, text="Playback")
        group.pack(fill="x", padx=8, pady=4)
        body = ttk.Frame(group, style="Panel.TFrame")
        body.pack(fill="x", padx=8, pady=8)
        self.loop_var = tk.BooleanVar(value=DEFAULT_LOOP)
        ttk.Checkbutton(body, text="Loop the current clip until the next one is ready (default on)",
                        variable=self.loop_var, command=self._on_loop_changed).pack(anchor="w")
        self.stay_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(body, text="Stay in place: no horizontal root motion (default off)",
                        variable=self.stay_var, command=self._on_stay_changed).pack(anchor="w", pady=(2, 0))
        ttk.Label(body, text="   applies to clips that finish generating after the change",
                  style="Dim.TLabel").pack(anchor="w")
        self.speed_var = tk.DoubleVar(value=DEFAULT_SPEED)
        spin = self._spin_row(body, "Speed", self.speed_var, f"default {DEFAULT_SPEED:g}, from the next clip",
                              from_=0.1, to=4.0, increment=0.1, width=5)
        spin.configure(command=self._on_speed_changed)
        spin.bind("<Return>", lambda _e: self._on_speed_changed())
        spin.bind("<FocusOut>", lambda _e: self._on_speed_changed())

    def _build_library_group(self, parent: tk.Widget) -> None:
        group = ttk.LabelFrame(parent, text="Library (cached clips, play offline)")
        group.pack(fill="x", padx=8, pady=4)
        body = ttk.Frame(group, style="Panel.TFrame")
        body.pack(fill="x", padx=8, pady=8)
        tree = ttk.Treeview(body, columns=("prompt", "params", "time"), show="headings", height=6,
                            selectmode="browse")
        for col, text, width, stretch in (("prompt", "prompt", 150, True), ("params", "seed · steps", 80, False),
                                          ("time", "gen time", 70, False)):
            tree.heading(col, text=text, anchor="w")
            tree.column(col, width=width, stretch=stretch, anchor="w")
        tree.pack(fill="x")
        tree.bind("<Double-1>", lambda _e: self._on_library_play())
        self.library_tree = tree
        btns = ttk.Frame(body, style="Panel.TFrame")
        btns.pack(fill="x", pady=(4, 0))
        ttk.Button(btns, text="Queue selected", style="Small.TButton", command=self._on_library_play).pack(side="left")
        ttk.Button(btns, text="Refresh", style="Small.TButton", command=self._refresh_library).pack(
            side="left", padx=(4, 0))
        ttk.Button(btns, text="Play file…", style="Small.TButton", command=self._on_play_file).pack(side="right")

    def _build_prompt_advanced(self, parent: tk.Widget) -> None:
        section = CollapsibleSection(parent, "Advanced", start_expanded=False)
        section.pack(fill="x", padx=8, pady=4)
        body = section.body
        self.spark_url_var = tk.StringVar(value=DEFAULT_SPARK_URL)
        self.spark_timeout_var = tk.DoubleVar(value=DEFAULT_SPARK_TIMEOUT_S)
        self.cache_dir_var = tk.StringVar(value=str(DEFAULT_CACHE))
        self.model_var = tk.StringVar(value=contract.DEFAULT_MODEL)
        self.rate_var = tk.DoubleVar(value=DEFAULT_RATE)
        self.send_face_var = tk.BooleanVar(value=True)
        self.dry_run_var = tk.BooleanVar(value=False)
        for label, var in (("Spark URL", self.spark_url_var), ("Request timeout (s)", self.spark_timeout_var),
                           ("Cache directory", self.cache_dir_var), ("Model", self.model_var),
                           ("Send rate (Hz)", self.rate_var)):
            row = ttk.Frame(body, style="Panel.TFrame")
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=label, style="Dim.TLabel").pack(side="left")
            ttk.Entry(row, textvariable=var, width=24).pack(side="right")
            var.trace_add("write", lambda *_: self._mark_prompt_dirty())
        for text, var in (("Send head channel (Live Link Face)", self.send_face_var),
                          ("Dry run: play, but send nothing", self.dry_run_var)):
            ttk.Checkbutton(body, text=text, variable=var, command=self._mark_prompt_dirty).pack(anchor="w")
        ttk.Label(body, text="Targets: Tracking › Advanced (shared by both lanes)", style="Dim.TLabel").pack(
            anchor="w", pady=(4, 0))
        self.prompt_apply_btn = ttk.Button(body, text="Apply", command=self._on_prompt_apply, state="disabled")
        self.prompt_apply_btn.pack(fill="x", pady=(6, 0))
        self.prompt_dirty_lbl = ttk.Label(body, text="", style="Dim.TLabel")
        self.prompt_dirty_lbl.pack(fill="x")

    # ---- restart-required dirty tracking --------------------------------

    def _mark_restart_dirty(self) -> None:
        if not self.controller.is_running:
            return  # not running yet - Start will just pick up current values
        self._dirty_while_running = True
        self.apply_restart_btn.configure(state="normal")
        self.dirty_lbl.configure(text="changes pending restart", foreground=WARN)

    def _clear_restart_dirty(self) -> None:
        self._dirty_while_running = False
        self.apply_restart_btn.configure(state="disabled")
        self.dirty_lbl.configure(text="")

    def _mark_prompt_dirty(self) -> None:
        self.prompt_apply_btn.configure(state="normal")
        self.prompt_dirty_lbl.configure(text="changes pending Apply", foreground=WARN)

    # ---- live parameter handlers ------------------------------------------

    def _set_face_alpha(self, smoothing: float) -> None:
        if self.controller.conductor is not None:
            self.controller.conductor.face_smoother.alpha = smoothing_to_alpha(smoothing)

    def _set_pose_alpha(self, smoothing: float) -> None:
        if self.controller.conductor is not None:
            self.controller.conductor.pose_smoother.alpha = smoothing_to_alpha(smoothing)

    def _on_torso_lean_changed(self) -> None:
        try:
            value = float(self.torso_lean_var.get())
        except (tk.TclError, ValueError):
            return
        if self.controller.conductor is not None:
            self.controller.conductor.pose_solver.torso_lean_offset_deg = value

    def _on_calibrate(self) -> None:
        conductor = self.controller.conductor
        if conductor is None:
            messagebox.showinfo("Calibrate upright", "Start the pipeline first.")
            return
        landmarks = conductor._last_valid_world_landmarks
        if not landmarks:
            messagebox.showinfo("Calibrate upright", "No pose detected yet - step into frame first.")
            return
        # Timed: a countdown to get back into position, then averaged over 30 frames.
        # The countdown is drawn into the video pane by the conductor itself, so it is
        # visible from across the room; _poll_calibration picks up the result.
        conductor.start_calibration()

    # ---- start / stop / restart (webcam lane) ----------------------------------

    def _collect_params(self) -> dict | None:
        def parse_optional_int(raw: str) -> int | None:
            raw = raw.strip()
            return int(raw) if raw else None

        try:
            params = dict(
                camera_index=int(self.camera_index_var.get()),
                camera_width=parse_optional_int(self.camera_width_var.get()),
                camera_height=parse_optional_int(self.camera_height_var.get()),
                holistic_model=self.holistic_model_var.get().strip(),
                # head_pose_model=self.head_pose_model_var.get().strip(),  # disabled - see CLAUDE.md
                face_ip=self.face_ip_var.get().strip(),
                face_port=int(self.face_port_var.get()),
                pose_ip=self.pose_ip_var.get().strip(),
                pose_port=int(self.pose_port_var.get()),
                face_smoothing_alpha=smoothing_to_alpha(float(self.face_alpha_slider.var.get())),
                pose_smoothing_alpha=smoothing_to_alpha(float(self.pose_alpha_slider.var.get())),
                torso_lean_offset_deg=float(self.torso_lean_var.get()),
                h_min_face_detection=float(self.h_min_face_detection_var.get()),
                h_min_face_landmarks=float(self.h_min_face_landmarks_var.get()),
                h_min_pose_detection=float(self.h_min_pose_detection_var.get()),
                h_min_pose_landmarks=float(self.h_min_pose_landmarks_var.get()),
                h_min_hand_landmarks=float(self.h_min_hand_landmarks_var.get()),
                # hp_min_face_detection=float(self.hp_min_face_detection_var.get()),
                # hp_min_face_presence=float(self.hp_min_face_presence_var.get()),
                # hp_min_tracking=float(self.hp_min_tracking_var.get()),
            )
        except (tk.TclError, ValueError) as exc:
            messagebox.showerror("Invalid input", f"Could not parse a field: {exc}")
            return None
        # Root translation panel: carried into the new Conductor, so a (re)start keeps
        # what is set there.
        root_settings = self._root_settings()
        if root_settings is None:
            messagebox.showerror("Invalid input", "Camera FOV is not a number")
            return None
        params.update(root_settings)

        for label, path in (("Holistic model", params["holistic_model"]),
                             # ("Head-pose model", params["head_pose_model"]),  # disabled - see CLAUDE.md
                             ):
            if not Path(path).exists():
                messagebox.showerror("Model not found", f"{label} not found at: {path}")
                return None
        return params

    def _on_start(self) -> None:
        if self._tracking_busy or self.controller.thread_alive:
            return
        params = self._collect_params()
        if params is None:
            return
        self.start_btn.configure(state="disabled")
        self.status_var.set("starting...")
        self.controller.start(params)
        self.root.after(200, self._check_startup)

    def _check_startup(self) -> None:
        error = self.controller.take_construction_error()
        if error is not None:
            self.status_var.set("stopped")
            self.start_btn.configure(state="normal")
            messagebox.showerror("Pipeline failed to start", error)
            return
        if self.controller.is_running:
            self.stop_btn.configure(state="normal")
            self.status_var.set("running")
            self._clear_restart_dirty()
            return
        if not self.controller.thread_alive:
            return  # stopped again before it finished starting
        # Still constructing (model load / camera open) - keep polling.
        self.root.after(200, self._check_startup)

    def _on_stop(self) -> None:
        self.stop_btn.configure(state="disabled")
        self.status_var.set("stopping...")
        self._tracking_busy = True

        def done(stopped) -> None:
            self._tracking_busy = False
            self.status_var.set("stopped" if stopped is True else "stop timed out - camera may still be held")
            self.start_btn.configure(state="normal")
            self._clear_restart_dirty()
        self._in_background("stop", self.controller.stop, done)

    def _on_apply_restart(self) -> None:
        params = self._collect_params()
        if params is None:
            return
        self.apply_restart_btn.configure(state="disabled")
        self.status_var.set("restarting...")
        self._tracking_busy = True

        def restart() -> bool:
            if not self.controller.stop():
                return False
            self.controller.start(params)
            return True

        def done(ok) -> None:
            self._tracking_busy = False
            if ok is True:
                self.root.after(200, self._check_startup)
            else:
                self.status_var.set("stop timed out - camera may still be held")
        self._in_background("restart", restart, done)

    # ---- both lanes: the status report, the procedural player -------------------

    def _collect_player_settings(self) -> dict | None:
        try:
            s = dict(pose_ip=self.pose_ip_var.get().strip(), pose_port=int(self.pose_port_var.get()),
                     face_ip=self.face_ip_var.get().strip(), face_port=int(self.face_port_var.get()),
                     rate=float(self.rate_var.get()), send_face=bool(self.send_face_var.get()),
                     dry_run=bool(self.dry_run_var.get()), loop=bool(self.loop_var.get()),
                     speed=self._speed_now)
        except (tk.TclError, ValueError) as exc:
            messagebox.showerror("Invalid input", f"Could not parse a field: {exc}")
            return None
        if not s["rate"] > 0:
            messagebox.showerror("Invalid input", "Send rate must be above 0 Hz.")
            return None
        return s

    def _make_player(self) -> LoopPlayer:
        """Called by ProceduralLane on a background thread, with the settings collected on
        the Tk thread before the start / restart began."""
        s = self._player_settings
        sender = Sender(s["pose_ip"], s["pose_port"], s["face_ip"], s["face_port"],
                        face=s["send_face"], dry_run=s["dry_run"], rate=s["rate"])
        player = LoopPlayer(sender, rate=s["rate"], speed=s["speed"], loop=s["loop"])

        def on_start(clip: Clip) -> None:
            # Runs on the 60 Hz thread, right after the clip is taken and before its
            # first sample: the one moment a speed change cannot make the clip jump.
            player.speed = self._speed_now
            self._post("started", (id(clip.motion), time.perf_counter(), player.speed))
        player.on_start = on_start
        return player

    def _player_started(self, err) -> None:
        self._prompt_busy = False
        if err:
            self.prompt_msg.configure(text=f"✗ {err}", foreground=ERROR)
        self._render_status()
        self._refresh_prompt_views()

    def _on_toggle_sending(self, lane: str) -> None:
        """The status report's button: mute or unmute one lane. The lane keeps running;
        its own thread sends the held present=0 frame on its next frame / tick."""
        if lane == TRACKING:
            self.controller.set_sending(not self.controller.sending)
        else:
            self.procedural.set_sending(not self.procedural.sending)
        self._render_status()

    def _on_tab_changed(self, _event=None) -> None:
        """The tabs are views only (2026-10-16): showing one starts or stops nothing."""
        if self._closing:
            return
        if self._tracking_tab_shown():
            self.health.active.clear()
            self._schedule_fit()
        else:
            self._fit_prompt_height()
            self.health.active.set()
            self.health.poke()
            self._refresh_library()
            self._on_prompt_subtab()

    # ---- Prompt tab actions ----------------------------------------------------

    def _new_item(self, title: str, **kw) -> Item:
        item = Item(id=self._next_item_id, title=title, epoch=self.procedural.epoch, **kw)
        self._next_item_id += 1
        self.items[item.id] = item
        return item

    def _enqueue_item(self, item: Item) -> None:
        # One procedural player, the last one used wins (Malte, 2026-12-09): a clip queued
        # here ends a running sequence; its block on air loops until this clip takes over.
        if self.sequencer.release():
            self.seq_view.message("the Queue took the player over: the sequence stopped")
        if item.interrupt:
            self.queue_ids.insert(0, item.id)
        else:
            order = self._play_order()
            item.after = self.items[order[-1]] if order else None
            self.queue_ids.append(item.id)
        self.worker.submit(item, urgent=item.interrupt)
        if item.interrupt:
            self._rechain()
        self._refresh_prompt_views()

    def _play_order(self) -> list[int]:
        """The clip on air, then the queue: what plays after what."""
        return ([self.playing_id] if self.playing_id is not None else []) + list(self.queue_ids)

    def _rechain(self) -> None:
        """Seamless queue: every request continues the item before it in play order. After
        a reorder, a removal, a failure or an Interrupt, an item whose predecessor changed is
        generated again (a cache hit if that order existed before): waiting - it just reads
        the new predecessor when its turn comes; generating - the worker notices and posts
        "rechain"; ready - taken out of the player and queued again. Not when its new
        predecessor is an Interrupt still generating: the Interrupt's splice takes it out of
        the player itself, and until then it keeps the current clip from looping."""
        order = self._play_order()
        drop: set[int] = set()
        for k, i in enumerate(order):
            item = self.items[i]
            if i == self.playing_id or item.request is None or item.interrupt:
                continue
            want = self.items[order[k - 1]] if k > 0 else None
            if item.after is want:
                continue
            item.after = want
            if item.state == READY and not (want is not None and want.interrupt and not want.delivered):
                if item.motion is not None:
                    drop.add(id(item.motion))
                item.back_to_waiting()
                self.worker.submit(item)
        if drop:
            self._sync_player_queue(drop)

    @staticmethod
    def _request_details(req: contract.GenerationRequest) -> str:
        return f"{req.seed} · {req.num_frames / contract.KIMODO_FPS:g} s · {req.steps}"

    def _on_submit_prompt(self) -> None:
        line = self.prompt_var.get().strip()
        if not line:
            return
        try:
            seed = "random" if self.seed_random_var.get() else int(self.seed_var.get())
            req = parse_prompt(line, float(self.seconds_var.get()), int(self.steps_var.get()), seed,
                               self.model_var.get().strip())
        except (ValueError, tk.TclError) as e:
            self.prompt_msg.configure(text=f"✗ {e}", foreground=ERROR)
            return
        self._enqueue_item(self._new_item(req.prompt, request=req, details=self._request_details(req)))
        self.prompt_msg.configure(text=f"→ {req.prompt!r} seed {req.seed}, {req.num_frames} frames, "
                                       f"{req.steps} steps", foreground=FG_DIM)
        self.prompt_var.set("")

    def _on_interrupt_prompt(self) -> None:
        """Interrupt: the prompt cuts into the clip on air as soon as the safety margin
        allows, continuing it seamlessly; the queue follows it (generated again)."""
        line = self.prompt_var.get().strip()
        if not line:
            return
        try:
            seed = "random" if self.seed_random_var.get() else int(self.seed_var.get())
            req = parse_prompt(line, float(self.seconds_var.get()), int(self.steps_var.get()), seed,
                               self.model_var.get().strip())
        except (ValueError, tk.TclError) as e:
            self.prompt_msg.configure(text=f"✗ {e}", foreground=ERROR)
            return
        self._enqueue_item(self._new_item(req.prompt, request=req, interrupt=True,
                                          details="interrupt · " + self._request_details(req)))
        safety = math.ceil(self.worker.latency_s * contract.KIMODO_FPS) + self.worker.MARGIN_FRAMES
        self.prompt_msg.configure(text=f"⇥ interrupt {req.prompt!r}: cuts in about "
                                       f"{safety / contract.KIMODO_FPS:.1f} s ahead of playback",
                                  foreground=FG_DIM)
        self.prompt_var.set("")

    def _on_seed_random(self) -> None:
        self.seed_entry.configure(state="disabled" if self.seed_random_var.get() else "normal")

    def _on_loop_changed(self) -> None:
        # LoopPlayer reads .loop every tick: live, no restart.
        with self.procedural.lock:
            if self.procedural.player is not None:
                self.procedural.player.loop = bool(self.loop_var.get())

    def _on_stay_changed(self) -> None:
        self._stay_in_place = bool(self.stay_var.get())

    def _on_speed_changed(self) -> None:
        try:
            speed = float(self.speed_var.get())
        except (tk.TclError, ValueError):
            return
        if speed > 0:
            self._speed_now = speed   # picked up by on_start, i.e. from the next clip

    def _selected(self, tree: ttk.Treeview) -> Item | None:
        sel = tree.selection()
        return self.items.get(int(sel[0])) if sel else None

    def _on_move(self, step: int) -> None:
        """Reorder clips that are ready (already in the player's queue). Generating and
        waiting ones keep their place: they become ready in submission order."""
        item = self._selected(self.queue_tree)
        if item is None or item.state != READY:
            return
        ready = [i for i in self.queue_ids if self.items[i].state == READY]
        k = ready.index(item.id)
        j = k + step
        if not 0 <= j < len(ready):
            return
        ready[k], ready[j] = ready[j], ready[k]
        rest = [i for i in self.queue_ids if self.items[i].state != READY]
        self.queue_ids = ready + rest
        self._sync_player_queue()
        self._rechain()          # the moved items follow something else now: generated again
        self._refresh_prompt_views()

    def _on_remove(self) -> None:
        item = self._selected(self.queue_tree)
        if item is not None:
            self._drop_from_queue([item.id])

    def _on_clear_queue(self) -> None:
        self._drop_from_queue(list(self.queue_ids))

    def _drop_from_queue(self, ids: list[int]) -> None:
        """Waiting: never generated. Generating: finishes into the cache, never plays.
        Ready: taken back out of the player."""
        drop: set[int] = set()
        for i in ids:
            item = self.items[i]
            item.cancelled = True
            if item.state == READY:
                if item.motion is not None:
                    drop.add(id(item.motion))   # before _to_history frees it
                item.advance(NOT_PLAYED)
                item.note = "removed"
                self._to_history(i)
            elif item.state == WAITING:
                item.advance(CANCELLED)
                self._to_history(i)
            else:   # generating: stays listed until it lands, then goes to history
                item.note = "removed - finishes into cache"
        self._sync_player_queue(drop)
        self._rechain()
        self._refresh_prompt_views()

    def _sync_player_queue(self, drop: set[int] = frozenset()) -> None:
        """Make the player's pending clips match the READY items, in list order, minus
        `drop` (ids of removed clips' motions). A clip the worker delivered a moment ago
        (its 'fetched' event not processed yet) is unknown here and keeps its place at
        the end. A drained clip keeps its motion alive, so its id() cannot be reused."""
        order = [id(self.items[i].motion) for i in self.queue_ids
                 if self.items[i].state == READY and self.items[i].motion is not None]

        def arrange(clips: list[Clip]) -> list[Clip]:
            by_motion = {id(c.motion): c for c in clips}
            out = [by_motion[m] for m in order if m in by_motion]
            ordered = set(order)
            out += [c for c in clips if id(c.motion) not in ordered and id(c.motion) not in drop]
            return out
        self.procedural.rearrange(arrange)

    def _on_next(self) -> None:
        with self.procedural.lock:
            if self.procedural.player is not None:
                self.procedural.player.skip()

    def _on_stop_playback(self) -> None:
        if self._prompt_busy:
            return
        self.sequencer.stop()      # the same player: a running sequence ends too
        self._prompt_busy = True
        self._render_status()

        def done(err) -> None:
            self._prompt_busy = False
            self._retire_session()
            if err:
                self.prompt_msg.configure(text=f"✗ {err}", foreground=ERROR)
            self._render_status()
            self._refresh_prompt_views()
        self._in_background("stop-playback", lambda: self.procedural.restart_player(carry=False), done)

    # ---- Sequencer sub-tab: the parts that touch the player's lifecycle ------------------

    def _on_seq_play(self, start_index: int) -> None:
        """Play (or Play from here): a fresh, empty player first - the Stop playback path,
        so the Queue's session ends exactly as there (its clip leaves the held frame, a
        generation in flight finishes into the cache) - then the sequence begins."""
        if self._prompt_busy or not self.sequencer.blocks:
            return
        self.sequencer.stop()
        self._prompt_busy = True
        self._render_status()
        self.seq_view.message("starting… (the Queue's playback ends: one procedural player)")

        def done(err) -> None:
            self._prompt_busy = False
            self._retire_session()
            if err:
                self.seq_view.message(f"✗ {err}", error=True)
            else:
                self.sequencer.begin(start_index)
                self.seq_view.message(f"playing from block {start_index + 1}; the rest is generated "
                                      f"in the background, in timeline order")
            self._render_status()
            self._refresh_prompt_views()
        self._in_background("sequence-play", lambda: self.procedural.restart_player(carry=False), done)

    def _on_seq_stop(self) -> None:
        """Stop: as Stop playback - the block on air leaves its held present=0 frame."""
        if self._prompt_busy:
            return
        self.sequencer.stop()
        self._prompt_busy = True
        self._render_status()

        def done(err) -> None:
            self._prompt_busy = False
            self._retire_session()
            self.seq_view.message(f"✗ {err}" if err else "stopped; generated blocks stay generated",
                                  error=bool(err))
            self._render_status()
            self._refresh_prompt_views()
        self._in_background("sequence-stop", lambda: self.procedural.restart_player(carry=False), done)

    def _on_replay(self) -> None:
        old = self._selected(self.history_tree)
        if old is None:
            return
        if old.request is not None:   # a cache hit by now, unless it failed
            item = self._new_item(old.title, request=old.request, details=old.details)
        else:
            item = self._new_item(old.title, file=old.file, details=old.details)
        self._enqueue_item(item)

    def _on_library_play(self) -> None:
        sel = self.library_tree.selection()
        if not sel:
            return
        entry = self._library[int(sel[0])]
        m = entry.meta
        details = f"{m.get('seed', '?')} · {m.get('num_frames', 0) / contract.KIMODO_FPS:g} s · {m.get('steps', '?')}"
        self._enqueue_item(self._new_item(str(m.get("prompt", entry.path.name)), file=entry.path, details=details))

    def _on_play_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Play a Kimodo BVH or a cached NPZ",
            filetypes=[("Kimodo clips", "*.bvh *.npz"), ("BVH", "*.bvh"), ("NPZ", "*.npz")])
        if path:
            p = Path(path)
            self._enqueue_item(self._new_item(p.name, file=p, details="file"))

    def _refresh_library(self) -> None:
        if self._library_loading:
            return
        self._library_loading = True
        cache = self._lane.cache
        self._in_background("library", cache.entries, self._show_library)

    def _show_library(self, entries) -> None:
        self._library_loading = False
        if not isinstance(entries, list):
            return
        self._library = list(reversed(entries))   # newest first
        rows = []
        for k, e in enumerate(self._library):
            m = e.meta
            gen = m.get("generation_s")
            rows.append((str(k), (m.get("prompt", e.path.name), f"{m.get('seed', '?')} · {m.get('steps', '?')}",
                                  f"{gen:.1f} s" if isinstance(gen, (int, float)) else "—"), ()))
        # iids are list positions here, so rebuild rather than sync
        self.library_tree.delete(*self.library_tree.get_children())
        for iid, values, tags in rows:
            self.library_tree.insert("", "end", iid=iid, values=values, tags=tags)
        self.seq_view.set_library(self._library)

    def _on_prompt_apply(self) -> None:
        if self._prompt_busy:
            return
        try:
            url = self.spark_url_var.get().strip()
            timeout = float(self.spark_timeout_var.get())
            cache_dir = Path(self.cache_dir_var.get().strip())
        except (tk.TclError, ValueError) as exc:
            messagebox.showerror("Invalid input", f"Could not parse a field: {exc}")
            return
        settings = self._collect_player_settings()
        if settings is None:
            return
        # The worker and the health thread read self._lane per job: swapping the whole
        # object is atomic, and a request already in flight finishes on the old one.
        self._lane = Lane(KimodoClient(url, timeout=timeout), ClipCache(cache_dir), self._retargeter)
        self.prompt_apply_btn.configure(state="disabled")
        self.prompt_dirty_lbl.configure(text="")
        self.health.poke()
        self._refresh_library()
        restart_keys = ("pose_ip", "pose_port", "face_ip", "face_port", "rate", "send_face", "dry_run")
        changed = any(settings[k] != self._player_settings.get(k) for k in restart_keys)
        if changed:
            self._player_settings = settings
            self._prompt_busy = True

            def done(err) -> None:
                self._prompt_busy = False
                if err:
                    self.prompt_msg.configure(text=f"✗ {err}", foreground=ERROR)
                self._render_status()
            self._in_background("player-restart", lambda: self.procedural.restart_player(carry=True), done)
        else:
            self._player_settings = settings

    # ---- Prompt tab state --------------------------------------------------------

    def _to_history(self, item_id: int) -> None:
        if item_id in self.queue_ids:
            self.queue_ids.remove(item_id)
        if self.playing_id == item_id:
            self.playing_id = None
        if item_id not in self.history_ids:
            self.history_ids.insert(0, item_id)
        item = self.items[item_id]
        if item.state not in (GENERATING, WAITING, READY, PLAYING):
            item.motion = None   # the history keeps the facts, not the frames

    def _retire_session(self) -> None:
        """The playback session ended (Stop playback): the clip stopped, nothing
        queued will play. A generation in flight finishes into the cache (its 'fetched'
        event comes back with delivered=False)."""
        if self.playing_id is not None:
            self.items[self.playing_id].advance(PLAYED)
            self._to_history(self.playing_id)
        for i in list(self.queue_ids):
            item = self.items[i]
            item.cancelled = True
            if item.state == READY:
                item.advance(NOT_PLAYED)
            elif item.state == WAITING:
                item.advance(CANCELLED)
            else:
                item.note = "not played - finishes into cache"
            self._to_history(i)
        self._end_signalled = False

    def _handle_event(self, kind: str, payload) -> None:
        if kind == "call":
            done, result = payload
            done(result)
        elif kind == "generating":
            item_id, t0 = payload
            item = self.items[item_id]
            if item.advance(GENERATING):
                item.started_at = t0
        elif kind == "fetched":
            item_id, motion, timing, delivered = payload
            item = self.items[item_id]
            for k, v in timing.items():
                setattr(item, k, v)
            if delivered:
                item.motion = motion
                early = self._early_start
                if early is not None and early[0] == id(motion):
                    # The 60 Hz thread started it before this event was processed.
                    self._early_start = None
                    self._mark_started(item, early[1], early[2])
                elif item.advance(READY) and item_id in self.queue_ids:
                    # Ready clips sit before the ones still generating/waiting: that is
                    # the order the player will take them in.
                    self.queue_ids.remove(item_id)
                    n_ready = sum(1 for i in self.queue_ids if self.items[i].state in (READY,))
                    self.queue_ids.insert(n_ready, item_id)
            else:
                item.advance(NOT_PLAYED)
                item.note = "not played - cached" if item.source in ("spark", "server cache") else "not played"
                self._to_history(item_id)
            if item.source in ("spark", "server cache"):
                self._refresh_library()
        elif kind == "failed":
            item_id, message = payload
            item = self.items[item_id]
            item.error = message
            item.advance(FAILED)
            self._to_history(item_id)
            self._rechain()
        elif kind == "cancelled":
            item = self.items[payload]
            item.advance(CANCELLED)
            self._to_history(payload)
            self._rechain()
        elif kind == "rechain":
            # Generated against a predecessor that changed meanwhile: again, behind the new one.
            item = self.items[payload]
            if item.id in self.queue_ids and not item.cancelled:
                item.back_to_waiting()
                self.worker.submit(item)
        elif kind == "spliced":
            # An Interrupt went in: the clips that were queued in the player followed the old
            # end and were taken out; they follow the Interrupt now.
            item_id, drained, cut = payload
            item = self.items[item_id]
            if item.id in self.queue_ids:
                self.queue_ids.remove(item.id)
                self.queue_ids.insert(0, item.id)
            for i in list(self.queue_ids):
                other = self.items[i]
                if other.motion is not None and id(other.motion) in drained:
                    other.back_to_waiting()
            self._rechain()
            for i in self.queue_ids:
                other = self.items[i]
                if other.state == WAITING and other.request is not None and not other.interrupt:
                    self.worker.submit(other)
            self.prompt_msg.configure(text=f"⇥ {item.title!r} spliced in"
                                           f"{f' at frame {cut}' if cut is not None else ' after this pass'}",
                                      foreground=FG_DIM)
        elif kind == "seq_fetched":
            info = payload[3]
            self.sequencer.on_fetched(*payload)
            if info.get("source") in ("spark", "server cache"):
                self._refresh_library()
        elif kind == "seq_failed":
            self.sequencer.on_failed(*payload)
        elif kind == "started":
            if self.sequencer.on_started(*payload):
                return          # a Sequencer block went on air, not a Queue item
            motion_id, t_start, speed = payload
            item = next((it for it in self.items.values() if it.motion is not None and id(it.motion) == motion_id),
                        None)
            if item is None:
                # Delivered, but its "fetched" event is still behind this one.
                self._early_start = payload
            else:
                self._mark_started(item, t_start, speed)
        elif kind == "health":
            self._render_health(*payload)
        elif kind == "spark_down":
            self._render_health(False, payload, self._lane.client.base_url)
            self.health.poke()

    def _mark_started(self, item: Item, t_start: float, speed: float) -> None:
        if self.playing_id is not None and self.playing_id != item.id:
            self.items[self.playing_id].advance(PLAYED)
            self._to_history(self.playing_id)
        item.advance(PLAYING)
        if item.id in self.queue_ids:
            self.queue_ids.remove(item.id)
        self.playing_id = item.id
        self._playing_since, self._playing_speed = t_start, speed
        self._end_signalled = False

    def _render_health(self, ok: bool, info, url: str) -> None:
        if ok:
            busy = bool(info.get("busy"))
            colour = WARN if busy else ACCENT
            text = (f"Spark reachable · {info.get('model', '?')} on {info.get('device', '?')}"
                    f" · {'busy (generating)' if busy else 'idle'}")
            if not info.get("loaded", True):
                colour, text = WARN, "Spark reachable, model still loading"
        else:
            colour = ERROR
            text = f"Spark not reachable ({url}): {str(info)[:140]}"
        self.spark_dot.itemconfigure(self._spark_oval, fill=colour)
        self.spark_lbl.configure(text=text)
        self.seq_view.set_spark(colour, text)

    def _check_end_of_clip(self) -> None:
        """Loop off: after the last clip's pass, LoopPlayer stops sending, leaving the
        final frame flagged present=1. Send the 'tracking lost' signal once instead, the
        same as a stop (hold_last: nothing, if the lane is muted and already holding).
        Main thread, but the 60 Hz thread is idle at this point (no clip); should a clip
        be enqueued in the same instant, Unreal sees one present=0 packet between two
        present=1 ones."""
        player = self.procedural.player
        if (player is None or self._end_signalled
                or not player.finished.is_set() or player.current is not None or player.queued):
            return
        player.hold_last()
        self._end_signalled = True
        if self.playing_id is not None:
            self.items[self.playing_id].advance(PLAYED)
            self._to_history(self.playing_id)

    # ---- Prompt tab rendering ------------------------------------------------------

    def _item_row(self, item: Item, now: float, line_pos: int | None) -> tuple[str, tuple, tuple]:
        if item.state == PLAYING:
            state = "▶ PLAYING"
        elif item.note:
            state = item.note
        else:
            state = item.state.upper() if item.state in QUEUE_STATES else item.state
        return (str(item.id), (state, item.title, item.details,
                               generation_time_text(item, now, line_pos)), (item.state,))

    def _refresh_prompt_views(self) -> None:
        now = time.perf_counter()
        rows, line = [], 0
        for i in self.queue_ids:
            item = self.items[i]
            pos = None
            if item.state in (WAITING, GENERATING):
                line += 1
                pos = line
            rows.append(self._item_row(item, now, pos))
        sync_tree(self.queue_tree, rows)
        sync_tree(self.history_tree, [self._item_row(self.items[i], now, None) for i in self.history_ids])
        self._render_now_playing()
        if self._sequencer_shown():
            self.seq_view.refresh()

    def _render_now_playing(self) -> None:
        item = self.items.get(self.playing_id) if self.playing_id is not None else None
        player = self.procedural.player
        if item is None or player is None:
            self.np_card.configure(highlightbackground=BORDER)
            self.np_badge.configure(text="■ NOTHING PLAYING", bg=BG_INPUT, fg=FG_DIM)
            if player is None:
                title = "The procedural player is not running."
            elif self.sequencer.active:
                title = "The Sequencer has the player (Prompt › Sequencer). A clip queued here takes over."
            else:
                title = "Type a prompt above, or queue a clip from the Library."
            self.np_title.configure(text=title, fg=FG_DIM)
            self.np_details.configure(text="")
            self.np_pass.configure(text="")
            self.np_progress.configure(value=0)
            return
        self.np_card.configure(highlightbackground=ACCENT)
        self.np_badge.configure(text="▶ NOW PLAYING", bg=ACCENT, fg=BG)
        self.np_title.configure(text=item.title, fg=FG)
        self.np_details.configure(text=f"seed · length · steps  {item.details}     "
                                       f"{generation_time_text(item, time.perf_counter())}"
                                       f"{'     stay in place' if item.held else ''}")
        duration = item.motion.duration_s if item.motion is not None else 0.0
        if duration > 0:
            t = (time.perf_counter() - self._playing_since) * self._playing_speed
            t = t % duration if player.loop else min(t, duration)
            self.np_progress.configure(value=1000 * t / duration)
            self.np_pass.configure(text=f"pass {player.passes + 1} · {t:4.1f} / {duration:.1f} s"
                                        f"{' · loop' if player.loop else ''}")

    def _render_status(self) -> None:
        """The status report: what each lane sends, to where, right now."""
        p = self.controller.params or {
            "pose_ip": self.pose_ip_var.get(), "pose_port": self.pose_port_var.get(),
            "face_ip": self.face_ip_var.get(), "face_port": self.face_port_var.get()}
        live = (f"{LIVE_TRACKING.pose_address} → {p['pose_ip']}:{p['pose_port']}"
                f" · {LIVE_TRACKING.face} → {p['face_ip']}:{p['face_port']}")
        if self._tracking_busy:
            row = "… stopping / restarting the camera", WARN
        elif not self.controller.thread_alive:
            row = "■ camera stopped - sending nothing", FG_DIM
        elif not self.controller.sending:
            row = "⏸ NOT SENDING - Unreal holds the last frame (present=0); tracking runs on", WARN
        elif not self.controller.is_running:
            row = "… starting the camera", FG_DIM
        else:
            row = f"▶ SENDING  {live}", ACCENT
        self._set_status_row(TRACKING, row, self.controller.sending)

        s = self._player_settings
        gen = f"{PROCEDURAL_GEN.pose_address} → {s.get('pose_ip')}:{s.get('pose_port')}" + (
            f" · {PROCEDURAL_GEN.face} → {s.get('face_ip')}:{s.get('face_port')}"
            if s.get("send_face") else " · face channel off")
        player = self.procedural.player
        if self._prompt_busy or self.procedural.busy:
            row = "… starting / restarting the player", WARN
        elif player is None:
            row = "✗ player not running - see the Prompt tab", ERROR
        elif s.get("dry_run"):
            row = "■ DRY RUN - sending nothing", WARN
        elif not self.procedural.sending:
            row = "⏸ NOT SENDING - Unreal holds the last frame (present=0); playback runs on", WARN
        elif player.current is None:
            row = "■ nothing playing", FG_DIM
        else:
            row = f"▶ SENDING  {gen}", ACCENT
        self._set_status_row(PROMPT, row, self.procedural.sending)

    def _set_status_row(self, lane: str, row: tuple[str, str], sending: bool) -> None:
        state = (row, sending)
        if self._status_texts.get(lane) == state:
            return
        self._status_texts[lane] = state
        label, button = self.status_rows[lane]
        label.configure(text=row[0], fg=row[1])
        button.configure(text="Stop sending" if sending else "Resume sending")

    # ---- closing ------------------------------------------------------------

    def _on_close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self.root.title("Mocap Conductor - stopping…")
        def shutdown() -> None:
            self.sequencer.close()
            self.procedural.shutdown()
            self.controller.stop()
        self._in_background("shutdown", shutdown, lambda _r: self.root.destroy())

    # ---- frame pump / FPS / event pump ---------------------------------------------

    def _poll(self) -> None:
        if self._closing:
            # Still pump events: the shutdown thread reports back through them.
            self._drain_events()
            self.root.after(self.POLL_MS, self._poll)
            return
        try:
            frame = self.frame_queue.get_nowait()
        except queue.Empty:
            frame = None

        if frame is not None and self._tracking_tab_shown():
            self._frame_times.append(time.perf_counter())
            self._render_frame(frame)

        # Detect a pipeline thread that died without going through Stop
        # (e.g. camera unplugged) and reflect it in the UI instead of
        # silently leaving Stop enabled for a thread that no longer exists.
        if self.status_var.get() == "running" and not self.controller.is_running and not self._tracking_busy:
            self.status_var.set("stopped (pipeline exited unexpectedly)")
            self.start_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
            self._clear_restart_dirty()

        self._poll_calibration()
        self._poll_tracking()
        self._drain_events()
        self._check_end_of_clip()
        if self.sequencer.tick():
            self.seq_view.message("the sequence ended: Unreal holds the last frame (present=0)")
        if self._sequencer_shown():
            self.seq_view.update_playhead()
        self._tick += 1
        if self._tick % self.PROMPT_REFRESH_EVERY == 0:
            self._render_status()
            if not self._tracking_tab_shown():
                self._refresh_prompt_views()
        self.root.after(self.POLL_MS, self._poll)

    def _drain_events(self) -> None:
        changed = False
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            self._handle_event(kind, payload)
            changed = changed or kind != "call"
        if changed and not self._closing:
            self._refresh_prompt_views()

    def _poll_tracking(self) -> None:
        conductor = self.controller.conductor
        for key, lbl in self.tracking_lbls.items():
            if conductor is None or not self.controller.is_running:
                lbl.configure(text="")
                continue
            tracking = getattr(conductor, f"{key}_tracking", False)
            lbl.configure(text=f"{key.upper()} {'TRACKING' if tracking else 'SEARCHING'}",
                          foreground=ACCENT if tracking else ERROR)

    def _poll_calibration(self) -> None:
        """Mirror a running timed calibration into the lean spinbox once it lands.
        The countdown itself is drawn into the video pane by the conductor - this only
        picks up the averaged result, on the main thread like every other widget write."""
        conductor = self.controller.conductor
        state = getattr(conductor, "calibration_state", None) if conductor else None
        if state is not None and state.phase == "done" and not self._calibration_applied:
            self.torso_lean_var.set(round(state.lean_offset_deg, 1))
            self._calibration_applied = True
        elif state is None or state.phase != "done":
            self._calibration_applied = False

    def _render_frame(self, frame) -> None:
        self._last_frame = frame
        h, w = frame.shape[:2]
        self._capture_aspect = w / h
        if self._fitted_aspect is None or abs(self._capture_aspect - self._fitted_aspect) > 1e-3:
            # New camera or resolution: refit, then this and later frames fill the pane.
            self._fit_height_to_video()

        canvas_w = max(self.canvas.winfo_width(), 1)
        canvas_h = max(self.canvas.winfo_height(), 1)
        scale = min(canvas_w / w, canvas_h / h)
        draw_w, draw_h = max(1, int(w * scale)), max(1, int(h * scale))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb).resize((draw_w, draw_h), Image.BILINEAR)

        # Drawn as a Tk label next to the status text, not burned into the
        # frame - conductor's own debug overlay already puts status text in
        # the top-left corner (_draw_debug), and stacking ours on top of it
        # there was unreadable.
        if self._fps_enabled.get() and len(self._frame_times) >= 2:
            fps = (len(self._frame_times) - 1) / (self._frame_times[-1] - self._frame_times[0])
            self.fps_var.set(f"{fps:5.1f} fps")
        else:
            self.fps_var.set("")

        self._photo_image = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(canvas_w // 2, canvas_h // 2, image=self._photo_image, anchor="center")

    def _show_placeholder(self, text: str) -> None:
        self._last_frame = None
        self.canvas.delete("all")
        self._placeholder_text_id = self.canvas.create_text(
            self.canvas.winfo_width() // 2, self.canvas.winfo_height() // 2,
            text=text, fill=FG_DIM, font=("Segoe UI", 14), anchor="center")

    # ---- entry point -----------------------------------------------------

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    App().run()


if __name__ == "__main__":
    main()
