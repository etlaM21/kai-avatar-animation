"""The seamless queue's scheduler: turns prompts into segments that continue the timeline
(docs/seamless-motion-queue.md, "Windows side"). One worker thread, one request at a time.

Two modes:

    append      the prompt plays after what is already scheduled - after the last
                segment the user asked for; idle filler that has not played yet is
                replaced, so a prompt never waits behind idle motion.
    interrupt   the prompt takes over as soon as it can: at the cut
                    cut = floor(playhead) + 1 + safety_frames
                taken when the request goes out. The unplayed future is dropped only when
                the new segment ARRIVES and the playhead is still before the cut: until
                then the old frames keep playing, so there is never a gap. If the playhead
                has already reached the cut, the segment was conditioned on frames that
                have since played: it is discarded (never spliced), the latency estimate
                goes up, and the request goes out again with a later cut.

Every segment's history is the N frames before its cut, read from the timeline itself -
so a segment continues exactly what will have played before it.

safety_frames = ceil(latency_estimate * fps) + margin_frames. The estimate is a moving
average of real generation times (a late arrival raises it at once).

Idle filler: with nothing queued and less than `low_water` seconds unplayed, the worker
generates the idle prompt (continuing the timeline like any other segment), so the
player is never starved while the Spark is up. If it starves anyway (the Spark is down,
nothing cached), the player loops the last segment - never a frozen pose - and the next
segment continues from that segment's end.

Failures (Spark down, a refused clip) are one event line; the job is dropped, as in the
REPL. Idle filling pauses for `failure_backoff_s` after a failure, so a dead Spark is not
asked 20 times a second.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Callable

from . import kimodo_contract as contract
from .kimodo_contract import GenerationRequest
from .segment_generator import SegmentGenerator
from .timeline import Segment, TimelineBuffer

APPEND, INTERRUPT = "append", "interrupt"


@dataclass
class MotionQueueConfig:
    history_frames: int = contract.DEFAULT_HISTORY_FRAMES     # N, 1..10
    margin_frames: int = 6                 # on top of the latency estimate (0.2 s at 30 fps)
    initial_latency_s: float = 3.0         # until the first generation is measured
    latency_alpha: float = 0.5             # moving-average weight of the newest time
    late_factor: float = 1.25              # a late arrival: estimate = max(est, took) * this
    low_water_s: float = 2.0               # idle filling starts below this much unplayed motion
    idle_prompt: str | None = "A person stands relaxed, shifting weight slightly"
    idle_seconds: float = 4.0
    idle_seed: int = 0
    steps: int = contract.DEFAULT_STEPS
    max_attempts: int = 4                  # per job, counting late arrivals
    failure_backoff_s: float = 5.0

    def __post_init__(self) -> None:
        if not 1 <= self.history_frames <= contract.MAX_HISTORY_FRAMES:
            raise ValueError(f"history_frames must be 1..{contract.MAX_HISTORY_FRAMES}")


@dataclass
class Job:
    request: GenerationRequest             # plain; the history is added when it goes out
    mode: str = APPEND
    idle: bool = False


class MotionScheduler:
    def __init__(self, generator: SegmentGenerator, buffer: TimelineBuffer,
                 config: MotionQueueConfig | None = None,
                 on_event: Callable[[str, str], None] | None = None) -> None:
        self.generator = generator
        self.buffer = buffer
        self.config = config or MotionQueueConfig()
        self.on_event = on_event
        self.events: deque[tuple[str, str]] = deque(maxlen=500)
        self.jobs: queue.Queue[Job] = queue.Queue()
        self.latency_s = self.config.initial_latency_s
        self.busy = False                   # a request is out
        self._backoff_until = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---- control (any thread) --------------------------------------------------------
    def append(self, request: GenerationRequest) -> None:
        self.jobs.put(Job(request, APPEND))

    def interrupt(self, request: GenerationRequest) -> None:
        self.jobs.put(Job(request, INTERRUPT))

    def clear_queue(self) -> int:
        n = 0
        while True:
            try:
                self.jobs.get_nowait()
                n += 1
            except queue.Empty:
                return n

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="motion-scheduler", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Waits for a request in flight (it cannot be interrupted) up to `timeout`."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)

    # ---- numbers ---------------------------------------------------------------------
    def safety_frames(self) -> int:
        return math.ceil(self.latency_s * self.buffer.fps) + self.config.margin_frames

    def _event(self, kind: str, text: str) -> None:
        self.events.append((kind, text))
        if self.on_event is not None:
            self.on_event(kind, text)

    # ---- the worker ------------------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            self.process_one(timeout=0.05)

    def idle_job(self) -> Job | None:
        """The idle filler, if one is due now."""
        c = self.config
        if not c.idle_prompt or time.monotonic() < self._backoff_until or self.buffer.empty:
            return None
        if self.buffer.unplayed_frames() / self.buffer.fps >= max(c.low_water_s, self.latency_s + 0.5):
            return None
        return Job(GenerationRequest.build(c.idle_prompt, c.idle_seed, c.idle_seconds, c.steps), APPEND, idle=True)

    def process_one(self, timeout: float = 0.0) -> bool:
        """Take one job (or the idle filler) and run it to the end on THIS thread. The
        worker's loop body; the checks call it directly for deterministic timing.
        Returns whether there was anything to do."""
        try:
            job = self.jobs.get(timeout=timeout) if timeout > 0 else self.jobs.get_nowait()
        except queue.Empty:
            job = self.idle_job()
            if job is None:
                return False
        self.busy = True
        try:
            self._process(job)
        finally:
            self.busy = False
        return True

    def _cut(self, job: Job) -> int:
        """Where the new segment goes, in absolute frames (buffer lock held)."""
        b = self.buffer
        if b.empty or job.idle:
            return b.tail                 # idle only ever appends (never replaces idle with idle)
        earliest = math.floor(b.playhead) + 1 + self.safety_frames()
        if job.mode == INTERRUPT:
            return min(earliest, b.tail)
        user_end = max((s.end for s in b.segments if not s.meta.get("idle")), default=b.base)
        return min(max(earliest, user_end), b.tail)

    def _process(self, job: Job) -> None:
        c = self.config
        label = f"{'idle' if job.idle else job.mode} {job.request.prompt!r}"
        for attempt in range(1, c.max_attempts + 1):
            with self.buffer.lock:
                cut = self._cut(job)
                version = self.buffer.version
                history = self.buffer.history_window(cut, c.history_frames)
            req = job.request
            if history is not None:
                # Kimodo's limit counts the history overlap too.
                room = contract.MAX_TOTAL_FRAMES - history.num_frames
                if req.num_frames > room:
                    req = replace(req, num_frames=room)
                req = req.chained(history)
            t0 = time.perf_counter()
            try:
                seg = self.generator.generate(req)
            except Exception as e:  # SparkUnavailable, GenerationFailed, ContractError, ...
                self._backoff_until = time.monotonic() + c.failure_backoff_s
                self._event("failed", f"{label}: {type(e).__name__}: {e}")
                return
            took = time.perf_counter() - t0
            if not seg.meta.get("from_cache"):
                a = c.latency_alpha
                self.latency_s = (1 - a) * self.latency_s + a * took
            seg.meta["idle"] = job.idle
            seg.meta["mode"] = job.mode
            with self.buffer.lock:
                b = self.buffer
                if b.version != version:
                    self._event("stale", f"{label}: the timeline changed during the request; again")
                    continue
                if cut < b.tail:
                    if math.floor(b.playhead) + 1 >= cut:
                        self.latency_s = max(self.latency_s, took) * c.late_factor
                        self._event("late", f"{label}: arrived after {took:.2f} s, the playhead had passed "
                                            f"the cut; again with {self.safety_frames()} frames of safety")
                        continue
                    dropped = b.truncate_after(cut)
                else:
                    dropped = 0
                b.append(seg)
            self._event("spliced", f"{label}: frames {seg.start}..{seg.end - 1}"
                                   f"{f', replacing {dropped} unplayed' if dropped else ''}"
                                   f" ({took:.2f} s{', cache' if seg.meta.get('from_cache') else ''})")
            return
        self._event("failed", f"{label}: gave up after {c.max_attempts} late arrivals")
