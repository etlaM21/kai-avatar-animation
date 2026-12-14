"""60 Hz player: the current clip loops; a queued clip takes over when the current pass
ends. Feeds the existing mirroring encoders unchanged.

Deliberately plain for v1 (agreed with Malte, 2026-10-07): the retargeted data is
played exactly as it comes - no re-centring, no heading alignment, no crossfade, no
stage box, no idle loop. A new clip may start somewhere else and facing elsewhere;
that is expected. Those layers come once the base system is proven.

What is NOT optional (CLAUDE.md, procedural invariants 6 and 9): this thread never
waits on the network, the disk or the retarget - clips arrive already retargeted
through a queue - and every pose packet is the full 421 floats with present=1 while
playing.

`sending` (the GUI's "Stop sending", 2026-10-16) mutes the player without stopping it:
time and the queue run on, nothing is sent. The tick it turns off on, the last pose
sent goes out once more with present=0, so Unreal holds that frame; on again, the
clip continues from wherever playback is by then.

Seamless hand-over (2026-12-14, docs/seamless-motion-queue.md): a chained clip's first
frame is the frame that follows the previous clip's last one. So between the last frame of
a pass and the end of the pass (one source frame, 1/30 s) the player slerps towards the
first frame of whatever plays next - the queued clip, or with nothing queued the same clip
again - and the time past the end of a pass carries over into the next one. For chained
clips that is the continuous motion; for unrelated clips it replaces the old "hold the last
frame, then jump" with a 1/30 s blend. splice() cuts the current pass short at a frame (the
Queue's Interrupt), skip() still cuts at once.
"""

from __future__ import annotations

import queue
import socket
import threading
import time
from dataclasses import dataclass
from typing import Callable

from procedural_animation.retarget import STREAMED_BONES, RetargetedMotion, blend_frames, to_bone_transforms

from live_link.face import LiveLinkFaceEncoder, head_rotation_to_curves
from live_link.pose_osc import LiveLinkPoseOSCEncoder
from live_link.subjects import PROCEDURAL_GEN

POSE_OSC_PORT = 9001         # conductor.py's defaults
LIVE_LINK_FACE_PORT = 11111


class Sender:
    """What conductor.py sends: the pose over OSC, the head over Live Link Face
    (neutral blendshapes), but to the generated-motion lane's own Live Link subjects
    (live_link.subjects.PROCEDURAL_GEN). dry_run sends nothing but counts."""

    def __init__(self, pose_ip: str = "127.0.0.1", pose_port: int = POSE_OSC_PORT,
                 face_ip: str = "127.0.0.1", face_port: int = LIVE_LINK_FACE_PORT,
                 face: bool = True, dry_run: bool = False, rate: float = 60.0) -> None:
        self.pose = None if dry_run else LiveLinkPoseOSCEncoder(PROCEDURAL_GEN.pose, ip=pose_ip, port=pose_port)
        self.face_encoder = LiveLinkFaceEncoder(name=PROCEDURAL_GEN.face, fps=int(round(rate)))
        self.face_socket = None if (dry_run or not face) else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.face_target = (face_ip, face_port)
        self.sent = 0

    def send(self, bones, head) -> None:
        if self.pose is not None:
            self.pose.send(bones, present=True)
        if self.face_socket is not None:
            self.face_socket.sendto(self.face_encoder.encode(head_rotation_to_curves(head)), self.face_target)
        self.sent += 1

    def send_lost(self, bones) -> None:
        """conductor.py's 'tracking lost' signal: the last pose, present=0."""
        if self.pose is not None and bones is not None:
            self.pose.send(bones, present=False)

    def close(self) -> None:
        if self.face_socket is not None:
            self.face_socket.close()
            self.face_socket = None


@dataclass
class Clip:
    motion: RetargetedMotion
    label: str
    # splice(): the current pass ends at this frame instead of the clip's end (this pass only).
    end_frame: int | None = None

    def frames(self) -> int:
        return self.end_frame if self.end_frame is not None else self.motion.num_frames

    def duration_s(self) -> float:
        return self.frames() / self.motion.fps


class LoopPlayer:
    def __init__(self, sender: Sender, rate: float = 60.0, speed: float = 1.0, loop: bool = True,
                 on_start: Callable[[Clip], None] | None = None) -> None:
        self.sender = sender
        self.period = 1.0 / rate
        self.speed = speed
        self.loop = loop
        self.on_start = on_start
        self._pending: queue.Queue[Clip] = queue.Queue()
        self._stop = threading.Event()
        self._skip = threading.Event()
        self.finished = threading.Event()    # loop=False: everything queued has played once
        self.current: Clip | None = None
        self.passes = 0                      # completed passes of the current clip
        self.max_late_s = 0.0                # worst tick lateness, for the timing check
        self.sending = True                  # False = muted; read every tick (see module docstring)
        self._last_bones = None              # the last pose SENT (not merely sampled)
        self._holding = False                # the last packet sent was present=0
        # Guards the hand-over decision against splice(): held for a few statements a tick.
        self._lock = threading.Lock()
        self._t = 0.0                        # position in the current pass, seconds of clip time
        self._thread = threading.Thread(target=self._run, name="LoopPlayer", daemon=True)

    # -- control, from any thread -------------------------------------------
    def enqueue(self, motion: RetargetedMotion, label: str) -> None:
        self.finished.clear()
        self._pending.put(Clip(motion, label))

    def skip(self) -> None:
        """Cut to the next queued clip now instead of at the end of the pass."""
        self._skip.set()

    def clear_pending(self) -> list[Clip]:
        """Take every queued clip back out, in play order; the current clip keeps playing.

        Added for the GUI (2026-10-09): its queue can Remove, Clear and reorder clips that
        were already handed to this player. Without this, a clip in _pending could only
        ever play. The GUI drains, edits the list and enqueue()s the rest back in its new
        order. Draining is thread-safe against the 60 Hz thread: get_nowait() hands each
        clip to exactly one taker, so a clip is either drained here or started there, never
        both, and never lost. The CLI does not use it."""
        out: list[Clip] = []
        while True:
            try:
                out.append(self._pending.get_nowait())
            except queue.Empty:
                return out

    @property
    def queued(self) -> int:
        return self._pending.qsize()

    def position(self) -> tuple[Clip | None, float]:
        """(the clip on air, its position in source frames), as of the last tick."""
        with self._lock:
            c = self.current
            return c, (self._t * c.motion.fps if c is not None else 0.0)

    def splice(self, motion: RetargetedMotion, label: str, cut_from: Clip, at_frame: int) -> tuple[bool, list[Clip]]:
        """Interrupt: end the current pass at `at_frame` and play `motion` next - a clip
        generated to continue `cut_from`'s frames before at_frame. Refused (False) if another
        clip is on air by now, or playback has reached the cut (the new clip would continue
        frames that already played). On success the queued clips are taken out and returned
        (they followed the old end, so the caller generates them again)."""
        with self._lock:
            c = self.current
            if c is not cut_from:
                return False, []
            at_frame = max(1, min(at_frame, c.motion.num_frames))
            if int(self._t * c.motion.fps) + 1 >= at_frame:
                return False, []
            c.end_frame = at_frame
            drained = self.clear_pending()
            self.finished.clear()
            self._pending.put(Clip(motion, label))
            self._skip.clear()
            return True, drained

    def _peek_next(self) -> Clip | None:
        """What plays after the current pass: the first queued clip, or (loop) the same one.
        queue.Queue has no peek; its deque is read under its own mutex."""
        with self._pending.mutex:
            if self._pending.queue:
                return self._pending.queue[0]
        return self.current if self.loop else None

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._thread.join(timeout)
        self.hold_last()
        self.sender.close()

    def hold_last(self) -> None:
        """conductor.py's 'tracking lost' signal: the last pose sent, once more with
        present=0, so Unreal holds it - unless that already happened (muted, or the
        end of the last clip with loop off). Call it from the 60 Hz thread, or while
        that thread is stopped or idle."""
        if self._last_bones is not None and not self._holding:
            self.sender.send_lost(self._last_bones)
            self._holding = True

    # -- the 60 Hz thread ------------------------------------------------------
    def _take_next(self, start: float) -> bool:
        try:
            clip = self._pending.get_nowait()
        except queue.Empty:
            return False
        clip.end_frame = None
        self.current, self._clip_start, self.passes = clip, start, 0
        if self.on_start is not None:
            self.on_start(clip)
        return True

    def _sample(self, t: float):
        """The current clip at t, slerping past its last frame into what plays next."""
        c = self.current
        m = c.motion
        f = t * m.fps
        last = c.frames() - 1
        if f <= last:
            return m.sample(t)
        nxt = self._peek_next()
        if nxt is None:
            return m.sample(last / m.fps)
        return blend_frames(m, last, nxt.motion, 0, min(f - last, 1.0))

    def _run(self) -> None:
        next_tick = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            with self._lock:
                if self.current is None:
                    self._take_next(now)
                elif self._skip.is_set():
                    self._skip.clear()
                    self._take_next(now)

                if self.current is not None:
                    t = (now - self._clip_start) * self.speed
                    dur = self.current.duration_s()
                    if t >= dur:
                        # Carry the time past the end into the next pass: no frame is
                        # repeated or skipped at a seam.
                        over = min(t - dur, dur)
                        start = now - over / self.speed
                        self.passes += 1
                        self.current.end_frame = None        # a splice cuts one pass only
                        if self._take_next(start):
                            t = over
                        elif self.loop:
                            self._clip_start, t = start, over
                        else:
                            self.current = None
                            self.finished.set()
                    if self.current is not None:
                        self._t = t
            if self.current is not None:
                bones, head = self._sample(t)
                assert len(bones) == len(STREAMED_BONES) == 60
                if self.sending:
                    self._last_bones = bones
                    self._holding = False
                    self.sender.send(bones, head)
                else:
                    # From this thread, so no present=1 of this tick can overtake it.
                    self.hold_last()
            elif not self.sending:
                self.hold_last()

            next_tick += self.period
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                self.max_late_s = max(self.max_late_s, -delay)
                next_tick = time.perf_counter()  # fell behind: don't catch up in a burst


class TimelinePlayer:
    """The seamless queue's 60 Hz player (docs/seamless-motion-queue.md): plays ONE
    continuous timeline (timeline.TimelineBuffer) instead of separate clips, so it slerps
    across segment boundaries like anywhere else - a seam is just two neighbouring frames.

    The same rules as LoopPlayer: never waits on generation (the scheduler splices
    segments into the buffer under its lock, which this thread holds for microseconds);
    full 421-float packets with present=1; `sending` mutes with one held present=0 frame;
    stop() holds the last frame once.

    The playhead advances with real time (perf_counter between ticks, ticks scheduled on
    absolute times, no catch-up bursts). Past the last frame it loops the last segment
    (a hard cut, the one place there can be one: the buffer ran dry) and reports
    "starved" once per episode; a segment appended meanwhile continues from the last
    segment's end, so the timeline itself stays seamless. Before the first segment it
    sends nothing.
    """

    def __init__(self, sender: Sender, buffer, rate: float = 60.0,
                 on_event: Callable[[str, str], None] | None = None) -> None:
        self.sender = sender
        self.buffer = buffer
        self.period = 1.0 / rate
        self.on_event = on_event
        self.sending = True
        self.starved = 0                     # starvation episodes
        self.max_late_s = 0.0
        self._starving = False
        self._starved_tail = -1
        self._started = False
        self._last_bones = None
        self._holding = False
        self._last_trim = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="TimelinePlayer", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout)
        self.hold_last()
        self.sender.close()

    def hold_last(self) -> None:
        if self._last_bones is not None and not self._holding:
            self.sender.send_lost(self._last_bones)
            self._holding = True

    def advance(self, dt: float) -> float | None:
        """Move the playhead by dt seconds; returns the new position, None while empty."""
        b = self.buffer
        with b.lock:
            if b.empty:
                return None
            if not self._started:
                self._started = True
                ph = float(b.base)           # the first tick plays the first frame
            else:
                ph = b.playhead + dt * b.fps
            last = b.tail - 1
            if self._starving and b.tail != self._starved_tail:
                self._starving = False       # a new segment arrived: play on into it
            if ph > last:
                seg = b.segments[-1]
                span = seg.num_frames - 1
                ph = seg.start + ((ph - seg.start) % span if span > 0 else 0.0)
                if not self._starving:
                    self._starving, self._starved_tail = True, b.tail
                    self.starved += 1
                    if self.on_event is not None:
                        self.on_event("starved", f"nothing generated past frame {last}: "
                                                 f"looping {seg.label!r} until the next segment")
            b.playhead = ph
            return ph

    def tick(self, dt: float) -> None:
        """One player step: advance, sample, send (or hold). The thread's loop body; the
        checks drive it directly with a synthetic clock."""
        ph = self.advance(dt)
        if ph is None:
            if not self.sending:
                self.hold_last()
            return
        sample = self.buffer.sample(ph)
        if sample is None:
            return
        quats, pelvis, head = sample
        bones = to_bone_transforms(quats, pelvis)
        assert len(bones) == len(STREAMED_BONES) == 60
        if self.sending:
            self._last_bones = bones
            self._holding = False
            self.sender.send(bones, head)
        else:
            self.hold_last()

    def _run(self) -> None:
        next_tick = last = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            self.tick(now - last)
            last = now
            if now - self._last_trim > 1.0:
                self._last_trim = now
                self.buffer.trim_history()
            next_tick += self.period
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                self.max_late_s = max(self.max_late_s, -delay)
                next_tick = time.perf_counter()
