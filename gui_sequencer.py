"""
gui_sequencer.py - the Sequencer sub-tab of gui.py's Prompt tab (Malte, 2026-12-09).

A timeline of prompts, played in order into the procedural lane's one player:

    transport    Play, Continue, Stop. "Auto-continue": on, the next block follows at the
                 end of the current one; off, the current block loops until Continue (which
                 cuts at once). "Loop sequence": on, the first block follows the last; off,
                 the last block plays once and Unreal holds its last frame (present=0).
                 Save / Load a sequence as JSON (the blocks' requests and these settings).
    timeline     one track, left to right, scrolling sideways. Each block is one prompt,
                 as wide as its length (Kimodo: max 10 s), titled by the prompt, with an
                 ID: #xxxxxx, the first 6 hex of the clip's cache key - the same clip has
                 the same ID everywhere and in every session. One block at a time, packed
                 end to end: dragging changes the order only. Delete removes the selected
                 block, double-click edits it, right-click: play from here / edit / retry /
                 delete.
    prompt       text + length; Send appends a block and generates nothing. Advanced
                 (collapsed): steps, seed, stay in place. Inline /s /t /seed work too.
    generated    every clip in the disk cache, as blocks with their IDs, newest first, with
                 a filter. Drag one into the timeline (double-click appends it): it arrives
                 generated, a cache hit.

Play generates the first block (or takes it from the cache) and plays it; one background
thread generates the rest in timeline order, from the playing block onwards (then the
blocks before it), one request at a time - the Spark only generates one at a time anyway.
Blocks added while the sequence runs are generated too; after Stop nothing is requested
until the next Play. A generated block keeps its motion, so a second Play needs no Spark.
If the next block is not ready when the current one ends, the current one loops until it
is (CLAUDE.md, procedural invariant 6: never a frozen pose). A failed block is skipped
(right-click › Retry; Play retries every failed block).

Seamless (Malte, 2026-12-14; docs/seamless-motion-queue.md, "Sequencer"): every block is
generated to continue the motion before it - a Kimodo request with the previous block's
last N frames as its history - so the seams are continuous. What a block is generated
from therefore depends on its place in the timeline:

  auto-continue on   block 1 plain; block k continues block k-1's end. With "loop sequence"
                     the last block also ENDS on block 1's first N frames (a closing
                     window), and after the wrap block 1 plays from frame N.
  auto-continue off  every block starts and ends on the same window - block 1's first N
                     frames ("home"; block 1 is generated plainly once for it): each block
                     loops onto itself seamlessly, and Continue / the wrap are seamless too.

So a block is ready only if it was generated for its current place: a move, insert,
delete, edit or retry, or toggling either mode, regenerates every block whose
predecessor changed (in timeline order; a cache hit if that arrangement existed before).
The block on air is never replaced while it plays. Continue takes effect at the end of
the current pass - the seamless point. The block's ID is its chained clip's cache key
(the same as its file in "Generated motion"), unknown (#······) until what it follows is.
"Stay in place" is the Queue's rule (gui.held_in_place), applied when a block is handed
to the player, so a change applies from the next block on.

The Queue and the Sequencer share the one procedural player (subject Kai_ProceduralGen):
the last one used wins (Malte, 2026-12-09). Play here ends the Queue's session the way
Stop playback does; a clip queued in the Queue tab ends the sequence (release()), and the
block on air loops until that clip takes over.

SequencerLane is Tk-free: tests/gui_checks.py drives it with the real ProceduralLane,
LoopPlayer and a fake Spark. SequencerView is the Tk side. Neither imports gui.py: gui.py
runs as __main__, so importing it from here would load it a second time. What they need
from it is handed in - the ProceduralLane, held_in_place, the palette, CollapsibleSection.

Threads: everything here runs on the Tk main thread except SequencerLane's generation
thread, which only picks its next job under `lock` and reports through `post` (gui.py's
event queue), like the Queue's GenerationWorker.
"""
from __future__ import annotations

import dataclasses
import json
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, ttk
from tkinter import font as tkfont
from typing import Callable

from procedural_animation.procedural_conductor import DEFAULT_SEED, Lane, parse_prompt, parse_seed
from procedural_animation.retarget import RetargetedMotion
from remote_kimodo_service import kimodo_contract as contract
from remote_kimodo_service.clip_cache import CacheEntry
from remote_kimodo_service.kimodo_client import GenerationFailed, SparkUnavailable
from remote_kimodo_service.kimodo_contract import ContractError, GenerationRequest, MotionWindow
from remote_kimodo_service.player import Clip
from remote_kimodo_service.timeline import slice_motion

MODULE_ROOT = Path(__file__).resolve().parent
DEFAULT_SEQUENCE_DIR = MODULE_ROOT / "assets" / "kimodo" / "sequences"
SEQUENCE_FORMAT = "kai-sequence"
SEQUENCE_VERSION = 1

# Block states. A block is generated once and stays generated (its motion is kept).
PENDING, GENERATING, READY, FAILED = "pending", "generating", "ready", "failed"
MAX_FRAMES = round(contract.MAX_SECONDS * contract.KIMODO_FPS)


def block_id(request: GenerationRequest) -> str:
    """'#bad767': the start of the cache key, which also ends the cache file's name - so a
    block and its cached clip carry the same ID, in every session."""
    return "#" + request.cache_key()[:6]


def request_from_dict(d: dict) -> GenerationRequest:
    """A request from a saved sequence's block or a cached clip's meta_json (both use
    GenerationRequest.to_json()'s keys). num_frames is taken as it is, not re-derived
    from seconds, so the cache key - and with it the cache hit - is exactly the same.
    Raises ValueError with a readable message."""
    try:
        prompt = GenerationRequest.normalize_prompt(str(d["prompt"]))
        req = GenerationRequest(prompt=prompt, seed=int(d["seed"]), num_frames=int(d["num_frames"]),
                                steps=int(d["steps"]), model=str(d.get("model") or contract.DEFAULT_MODEL))
    except KeyError as e:
        raise ValueError(f"missing {e.args[0]!r}") from None
    except (TypeError, ValueError) as e:
        raise ValueError(f"bad value ({e})") from None
    if not prompt:
        raise ValueError("empty prompt")
    if not 1 <= req.num_frames <= MAX_FRAMES:
        raise ValueError(f"num_frames {req.num_frames} is outside 1..{MAX_FRAMES} ({contract.MAX_SECONDS:g} s)")
    if req.steps < 1:
        raise ValueError(f"steps {req.steps} < 1")
    return req


@dataclass(eq=False)
class Block:
    """One prompt on the timeline. Written on the Tk thread, except `state` and
    `started_at`, which the generation thread sets under SequencerLane.lock when it takes
    the block. `version` moves on with every edit, so a result for the old request is
    recognised and dropped."""
    uid: int
    request: GenerationRequest
    state: str = PENDING
    version: int = 0
    motion: RetargetedMotion | None = None
    started_at: float | None = None     # perf_counter when its generation began
    source: str = ""                    # "spark", "server cache", "cache"
    gen_s: float | None = None          # GPU time on the Spark (the original one, for cached clips)
    error: str = ""
    # Seamless: `made` is the (chained) request `motion`/`clip` were generated from; the
    # block is ready when it equals what its place needs now (`target_key`, set by
    # SequencerLane._refresh_states). base_*: block 1's plain clip, the "home" window of
    # auto-continue off.
    made: GenerationRequest | None = None
    clip: contract.KimodoClip | None = None
    base_made: GenerationRequest | None = None
    base_clip: contract.KimodoClip | None = None
    target_key: str | None = None

    @property
    def ident(self) -> str:
        return "#" + self.target_key[:6] if self.target_key else "#······"

    @property
    def title(self) -> str:
        return self.request.prompt

    @property
    def duration_s(self) -> float:
        if self.motion is not None:
            return self.motion.duration_s
        return self.request.num_frames / contract.KIMODO_FPS


def fetch_info(lane: Lane, req: GenerationRequest) -> tuple[RetargetedMotion, dict, contract.KimodoClip | None]:
    """Lane.fetch_detailed() (cache -> Spark -> validate -> retarget -> cache write), and
    where the clip came from - the same reading as gui.timing_from_fetched. A contract-v1
    cache file cannot be continued (no smoothed root): asked for again."""
    f = lane.fetch_detailed(req)
    if f.clip is not None and f.clip.smooth_root_pos is None:
        f = lane.fetch_detailed(req, refresh=True)
    r, meta = f.result, f.meta
    if r is None:
        info = dict(source="cache", gen_s=meta.get("generation_s"))
    elif r.server_cache:
        info = dict(source="server cache", gen_s=meta.get("generation_s"))
    else:
        info = dict(source="spark", gen_s=r.generation_s if r.generation_s is not None else meta.get("generation_s"))
    return f.motion, info, f.clip


class SequencerLane:
    """The sequence and its playback, for the GUI; Tk-free.

    Owned by the Tk thread: every method is called from it (or, in the tests, from one
    thread), except what the generation thread does in _run. Playback runs on the
    procedural lane's LoopPlayer, never a second player. This class only decides what
    sits in the player's queue: at most ONE clip, the block that should follow the one on
    air, put there through ProceduralLane.rearrange(). The player then takes it at the
    end of the current pass (auto-continue), or at once after skip() (Continue). While
    nothing is queued, the current block loops (player.loop stays True), except the last
    block of a sequence that does not loop, in auto-continue: that one plays once.

    Which block is on air is learnt from the player itself - its on_start callback posts
    ('started', id(motion), ...) and gui.py hands it to on_started() - never assumed, so a
    clip taken an instant before a reorder is still accounted for, and the next tick puts
    the right one behind it.

    hold(motion) is gui.held_in_place ("stay in place"). default_loop() is the Queue's
    Loop setting, given back to the player when the sequence lets go of it."""

    def __init__(self, get_lane: Callable[[], Lane], procedural, post: Callable[[str, object], None],
                 hold: Callable[[RetargetedMotion], RetargetedMotion],
                 default_loop: Callable[[], bool] = lambda: True) -> None:
        self.get_lane = get_lane
        self.procedural = procedural            # gui.ProceduralLane
        self.post = post
        self.hold = hold
        self.default_loop = default_loop
        self.lock = threading.Lock()            # blocks' order and states, against the generation thread
        self._cv = threading.Condition(self.lock)
        self.blocks: list[Block] = []
        self._next_uid = 1
        # Settings, live.
        self.auto_continue = True
        self.loop_sequence = True
        self.stay_in_place = False
        self.history_frames = contract.DEFAULT_HISTORY_FRAMES
        # The session (Play .. Stop / end / release).
        self.active = False
        self.started = False                    # a block has gone on air in this session
        self.finished = False                   # the last session ran out (loop sequence off)
        self.playing_uid: int | None = None     # on air (may have been deleted meanwhile)
        self.playing_since = 0.0                # perf_counter of its (re)start
        self.playing_speed = 1.0
        self.pending_uid: int | None = None     # handed to the player's queue, not on air yet
        self._pending_version = -1
        self.continue_requested = False         # Continue pressed; cut as soon as the next is ready
        self._skip_sent: int | None = None      # the block a Continue already asked the player to cut to
        self._resume_at = 0                     # where "next" is looked for when no block is on air
        self._in_player: dict[int, tuple[int, RetargetedMotion]] = {}   # id(motion) -> (uid, motion)
        self._pending_source: RetargetedMotion | None = None   # the motion behind the queued clip
        self._wrapped: tuple[int, RetargetedMotion] | None = None      # block 1 from frame N, by id(source)
        self._closed = False
        threading.Thread(target=self._run, name="sequencer-generation", daemon=True).start()

    # ---- the blocks (Tk thread) ------------------------------------------------------

    def find(self, uid: int | None) -> Block | None:
        return next((b for b in self.blocks if b.uid == uid), None)

    def index_of(self, uid: int | None) -> int | None:
        return next((i for i, b in enumerate(self.blocks) if b.uid == uid), None)

    def add(self, request: GenerationRequest, index: int | None = None) -> Block:
        """Send: a new block, not generated (unless the sequence is running)."""
        with self.lock:
            block = Block(self._next_uid, request)
            self._next_uid += 1
            self.blocks.insert(len(self.blocks) if index is None else max(0, min(index, len(self.blocks))), block)
            self._cv.notify()
        return block

    def move(self, uid: int, index: int) -> None:
        """Drag and drop: `index` counts in the list without the moved block."""
        with self.lock:
            block = self.find(uid)
            if block is None:
                return
            self.blocks.remove(block)
            self.blocks.insert(max(0, min(index, len(self.blocks))), block)
        self._schedule()

    def remove(self, uid: int) -> None:
        """A block on air plays its pass out; a generation in flight finishes into the
        cache. With the block on air gone, the one that took its place comes next."""
        with self.lock:
            i = self.index_of(uid)
            if i is None:
                return
            if uid == self.playing_uid:
                self._resume_at = i
            del self.blocks[i]
        self._schedule()

    def clear(self) -> None:
        with self.lock:
            self.blocks.clear()
            self._resume_at = 0
        self._schedule()

    def edit(self, uid: int, request: GenerationRequest) -> None:
        """A changed request is a new clip: back to 'not generated'. On air, the old motion
        finishes its pass."""
        with self.lock:
            block = self.find(uid)
            if block is None or block.request == request:
                return
            block.request = request
            block.version += 1
            block.state, block.motion, block.error, block.source, block.gen_s = PENDING, None, "", "", None
            self._cv.notify()
        self._schedule()

    def retry(self, uid: int) -> None:
        with self.lock:
            block = self.find(uid)
            if block is not None and block.state == FAILED:
                block.state, block.error = PENDING, ""
                self._cv.notify()

    # ---- the session (Tk thread) -------------------------------------------------------

    def begin(self, start_index: int = 0) -> None:
        """Play, from `start_index`. Call it once the player is fresh and empty (gui.py
        restarts it first, which also ends the Queue's session). Failed blocks are tried
        again."""
        with self.lock:
            for b in self.blocks:
                if b.state == FAILED:
                    b.state, b.error = PENDING, ""
            self.active, self.started, self.finished = True, False, False
            self.playing_uid = self.pending_uid = None
            self._pending_version = -1
            self.continue_requested, self._skip_sent = False, None
            self._resume_at = max(0, min(start_index, len(self.blocks)))
            self._in_player.clear()
            self._cv.notify()
        self._schedule()

    def stop(self) -> None:
        """Stop: the session ends here; gui.py then restarts the player (which sends the held
        present=0 frame). A generation in flight finishes into the cache and its block
        becomes ready; nothing else is requested."""
        self._end_session()

    def release(self) -> bool:
        """The Queue takes the player over: drop the block waiting in the player's queue and
        give it back the Queue's Loop setting. The block on air loops (or ends) until the
        Queue's clip takes over. True if a session was running."""
        if not self.active:
            return False
        self._set_pending(None)
        self._end_session()
        player = self.procedural.player
        if player is not None:
            player.loop = self.default_loop()
        return True

    def _end_session(self) -> None:
        with self.lock:
            self.active = self.started = False
            self.playing_uid = self.pending_uid = None
            self._pending_version = -1
            self.continue_requested, self._skip_sent = False, None

    def continue_(self) -> str | None:
        """Continue: the next block follows at the end of the current pass (the seamless
        point), or as soon as it is ready. Returns 'end' when there is no next block (loop
        sequence off, last block): gui.py then stops."""
        if not (self.active and self.started):
            return None
        nxt = self._next_index()
        if nxt is None:
            return "end"
        self.continue_requested = True
        self._schedule()
        return None

    def tick(self) -> bool:
        """Every GUI poll. Keeps the player's queue and loop flag matching the sequence, and
        notices the end of a sequence that does not loop (returns True once, then)."""
        if not self.active:
            return False
        player = self.procedural.player
        if player is None or self.procedural.busy:
            return False
        if (self.started and player.current is None and player.finished.is_set()
                and not player.queued and self.pending_uid is None):
            # The last block's pass is over and nothing follows: hold its last frame
            # (present=0, once - like the Queue with loop off), and the session is over.
            player.hold_last()
            self._end_session()
            self.finished = True
            player.loop = self.default_loop()
            return True
        self._schedule()
        return False

    # ---- events from gui.py's queue (Tk thread) ------------------------------------------

    def on_started(self, motion_id: int, t_start: float, speed: float) -> bool:
        """The player took a clip. True if it was one of ours (then the Queue ignores it)."""
        entry = self._in_player.get(motion_id)
        if entry is None:
            return False
        if not self.active:
            return True      # a block from an ended session, carried over by a player restart
        uid, _motion = entry
        self.playing_uid, self.started = uid, True
        self.playing_since, self.playing_speed = t_start, speed
        if self.pending_uid == uid:
            self.pending_uid, self._pending_version = None, -1
        self.continue_requested, self._skip_sent = False, None   # a new block is on air: Continue done
        self._in_player = {k: v for k, v in self._in_player.items()
                           if k == motion_id or v[0] == self.pending_uid}
        self._schedule()
        return True

    def on_fetched(self, uid: int, version: int, motion: RetargetedMotion, info: dict,
                   clip: contract.KimodoClip | None = None, made: GenerationRequest | None = None,
                   kind: str = "play") -> None:
        with self.lock:
            block = self.find(uid)
            if block is None or block.version != version:
                return      # deleted or edited meanwhile: the clip is in the cache, that is all
            plain = made is None or (made.history is None and made.closing is None)
            if kind == "base" or plain:
                block.base_made, block.base_clip = made or block.request, clip
            if kind == "play":
                block.motion, block.clip, block.made = motion, clip, made or block.request
                block.source, block.gen_s, block.error = info.get("source", ""), info.get("gen_s"), ""
            block.state = PENDING           # _refresh_states: READY if it fits its place now
            self._refresh_states()
        self._schedule()

    def on_failed(self, uid: int, version: int, message: str) -> None:
        block = self.find(uid)
        if block is None or block.version != version:
            return
        block.state, block.error = FAILED, message
        self._schedule()

    # ---- what follows what ---------------------------------------------------------------

    def _self_loop_mode(self) -> bool:
        """Every block loops onto itself (auto-continue off; or one block that loops)."""
        return not self.auto_continue or (len(self.blocks) == 1 and self.loop_sequence)

    def _fit(self, req: GenerationRequest, history: MotionWindow) -> GenerationRequest:
        room = contract.MAX_TOTAL_FRAMES - history.num_frames
        return dataclasses.replace(req, num_frames=min(req.num_frames, room)) if req.num_frames > room else req

    def _window(self, clip: contract.KimodoClip | None, head: bool) -> MotionWindow | None:
        if clip is None or clip.smooth_root_pos is None:
            return None
        n = min(self.history_frames, clip.num_frames)
        return MotionWindow.head(clip, n) if head else MotionWindow.tail(clip, n)

    def _targets(self) -> list[GenerationRequest | None]:
        """Under lock: the request each block needs for its place now; None while what it
        depends on is not generated (or failed)."""
        n = len(self.blocks)
        out: list[GenerationRequest | None] = [None] * n
        if not n:
            return out
        if self._self_loop_mode():
            b0 = self.blocks[0]
            ok = b0.base_made is not None and b0.base_made.cache_key() == b0.request.cache_key()
            home = self._window(b0.base_clip, head=True) if ok else None
            if home is None:
                return out
            return [self._fit(b.request, home).chained(home, home) for b in self.blocks]
        for i, b in enumerate(self.blocks):
            if i == 0:
                t = b.request
            else:
                p = self.blocks[i - 1]
                # The block on air is never replaced, so what follows it continues it as it plays.
                usable = (p.uid == self.playing_uid and self.started and p.clip is not None) \
                    or self._fits(p, out[i - 1])
                hist = self._window(p.clip, head=False) if usable else None
                t = self._fit(b.request, hist).chained(hist) if hist is not None else None
            if t is not None and i == n - 1 and n >= 2 and self.loop_sequence:
                # The last block ends on block 1's first frames: the wrap is seamless.
                b0 = self.blocks[0]
                close = self._window(b0.clip, head=True) if self._fits(b0, out[0]) else None
                t = t.chained(t.history, close) if close is not None else None
            out[i] = t
        return out

    @staticmethod
    def _fits(b: Block, target: GenerationRequest | None) -> bool:
        return target is not None and b.made is not None and b.made.cache_key() == target.cache_key()

    def _needs_base(self) -> bool:
        b0 = self.blocks[0] if self.blocks else None
        return (b0 is not None and self._self_loop_mode() and b0.state != FAILED
                and (b0.base_made is None or b0.base_made.cache_key() != b0.request.cache_key()))

    def _refresh_states(self) -> list[GenerationRequest | None]:
        """Under lock: READY = generated for its place now (or on air); else PENDING."""
        targets = self._targets()
        for b, t in zip(self.blocks, targets):
            b.target_key = t.cache_key() if t is not None else None
            if b.state in (GENERATING, FAILED):
                continue
            on_air = b.uid == self.playing_uid and self.started and b.motion is not None
            b.state = READY if (self._fits(b, t) or on_air) else PENDING
        return targets

    def playing_block(self) -> Block | None:
        return self.find(self.playing_uid) if self.started else None

    def _start_of_search(self) -> int:
        i = self.index_of(self.playing_uid) if self.started else None
        return i + 1 if i is not None else self._resume_at

    def _next_index(self) -> int | None:
        """The block that plays after the one on air (or first, before anything played),
        skipping failed ones; None at the end of a sequence that does not loop. May be the
        block on air itself (the only playable one, looping)."""
        n = len(self.blocks)
        start = self._start_of_search()
        for k in range(n):
            i = start + k
            if i >= n:
                if not self.loop_sequence and self.started:
                    return None
                i -= n
            if self.blocks[i].state != FAILED:
                return i
        return None

    def next_block(self) -> Block | None:
        i = self._next_index()
        return self.blocks[i] if i is not None else None

    def _schedule(self) -> None:
        if not self.active:
            return
        player = self.procedural.player
        if player is None or self.procedural.busy:
            return      # retried on the next tick
        with self.lock:
            self._refresh_states()
            self._cv.notify()
        nxt = self.next_block()
        want: Block | None = None
        if nxt is not None and nxt.state == READY and (nxt.uid != self.playing_uid or not self.started):
            if not self.started:
                want = nxt                       # the player is idle: it starts at once
            elif self.auto_continue or self.continue_requested:
                # READY means generated for its place: it continues the block on air (or, in
                # auto-continue off, starts on the same home window the block on air ends
                # on). Queued, it takes over at the end of the pass - Continue included.
                want = nxt
        if nxt is not None and nxt.uid == self.playing_uid:
            self.continue_requested = False      # nothing else to go to: it just loops
        # Loop the block on air - unless it is the last of a sequence that does not loop,
        # in auto-continue: then it plays once and tick() holds its last frame.
        player.loop = not (self.started and nxt is None and self.auto_continue)
        if want is None:
            self._set_pending(None)
        elif (want.uid != self.pending_uid or want.version != self._pending_version
              or self._motion_for(want) is not self._pending_source):
            self._set_pending(want)

    def _set_pending(self, block: Block | None) -> None:
        """Make the player's queue hold exactly `block` (or nothing). rearrange() drains and
        refills under the procedural lane's lock, so the 60 Hz thread takes either the old
        clip or the new one, never both."""
        if block is None and self.pending_uid is None:
            return
        clip = None
        self._pending_source = self._motion_for(block) if block is not None else None
        if block is not None:
            motion = self._pending_source
            motion = self.hold(motion) if self.stay_in_place else motion
            self._in_player[id(motion)] = (block.uid, motion)   # keeps it alive: its id() stays unique
            clip = Clip(motion, f"{block.ident} {block.title}")
        ours = self._in_player
        self.procedural.rearrange(
            lambda clips: [c for c in clips if id(c.motion) not in ours] + ([clip] if clip else []))
        self.pending_uid = block.uid if block is not None else None
        self._pending_version = block.version if block is not None else -1

    def _motion_for(self, block: Block) -> RetargetedMotion | None:
        """What to queue for `block`: its motion - or, for block 1 right after the last block
        of a looping sequence (which ended on block 1's first N frames), block 1 from frame N."""
        m = block.motion
        if (m is None or not self.started or self._self_loop_mode() or not self.loop_sequence
                or len(self.blocks) < 2 or block is not self.blocks[0]):
            return m
        last = self.blocks[-1]
        if last.uid != self.playing_uid or last.made is None or last.made.closing is None:
            return m
        n = last.made.closing.num_frames
        if self._wrapped is None or self._wrapped[0] != id(m):
            self._wrapped = (id(m), slice_motion(m, n, m.num_frames))
        return self._wrapped[1]

    # ---- the generation thread ------------------------------------------------------------

    def _take_job(self) -> tuple[int, int, GenerationRequest, str] | None:
        """Under lock: the first block not generated for its place yet, from the one on air
        onwards, then the ones before it - only those whose predecessor is ready (the
        chain is generated in order). Never the block on air. Only while a session runs."""
        if not self.active or not self.blocks:
            return None
        targets = self._refresh_states()
        if self._needs_base():
            b0 = self.blocks[0]
            if b0.state != GENERATING:
                b0.state, b0.started_at = GENERATING, time.perf_counter()
                return b0.uid, b0.version, b0.request, "base"
            return None
        n = len(self.blocks)
        start = self._start_of_search() % n if n else 0
        for k in range(n):
            i = (start + k) % n
            b, t = self.blocks[i], targets[i]
            if b.state == PENDING and t is not None and not (b.uid == self.playing_uid and self.started):
                b.state, b.started_at = GENERATING, time.perf_counter()
                return b.uid, b.version, t, "play"
        return None

    def _run(self) -> None:
        while True:
            with self._cv:
                job = None
                while not self._closed and (job := self._take_job()) is None:
                    self._cv.wait(0.5)    # also re-checks now and then: active is set without notify in tests
                if self._closed:
                    return
            uid, version, req, kind = job
            try:
                motion, info, clip = fetch_info(self.get_lane(), req)
            except SparkUnavailable as e:
                self.post("seq_failed", (uid, version, f"Spark not reachable: {e}"))
                self.post("spark_down", str(e))
                continue
            except (GenerationFailed, ContractError, ValueError, OSError) as e:
                self.post("seq_failed", (uid, version, str(e)))
                continue
            except Exception as e:  # noqa: BLE001 - one line in the GUI, never a dead thread
                self.post("seq_failed", (uid, version, f"{type(e).__name__}: {e}"))
                continue
            self.post("seq_fetched", (uid, version, motion, info, clip, req, kind))

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    # ---- JSON ------------------------------------------------------------------------

    def to_json(self) -> dict:
        return {
            "format": SEQUENCE_FORMAT, "version": SEQUENCE_VERSION,
            "saved": datetime.now().isoformat(timespec="seconds"),
            "settings": {"auto_continue": self.auto_continue, "loop_sequence": self.loop_sequence,
                         "stay_in_place": self.stay_in_place},
            # The requests only: the clips themselves are in the cache (or are generated
            # again, identically for the same seed), so a sequence file stays small.
            "blocks": [b.request.to_json() for b in self.blocks],
        }

    def load_json(self, data: dict) -> None:
        """Replace the sequence with a saved one. Validated whole before anything changes;
        raises ValueError with a readable message. Call it while no session runs."""
        if not isinstance(data, dict) or data.get("format") != SEQUENCE_FORMAT:
            raise ValueError(f"not a sequence file (expected \"format\": \"{SEQUENCE_FORMAT}\")")
        if data.get("version") != SEQUENCE_VERSION:
            raise ValueError(f"sequence version {data.get('version')!r}, this GUI reads {SEQUENCE_VERSION}")
        raw = data.get("blocks")
        if not isinstance(raw, list):
            raise ValueError("\"blocks\" must be a list")
        requests = []
        for k, d in enumerate(raw, 1):
            if not isinstance(d, dict):
                raise ValueError(f"block {k}: not an object")
            try:
                requests.append(request_from_dict(d))
            except ValueError as e:
                raise ValueError(f"block {k}: {e}") from None
        settings = data.get("settings") or {}
        with self.lock:
            self.blocks = []
            self._resume_at = 0
        for req in requests:
            self.add(req)
        for key in ("auto_continue", "loop_sequence", "stay_in_place"):
            if isinstance(settings.get(key), bool):
                setattr(self, key, settings[key])


# ==== the Tk side ===========================================================================

def _elide(text: str, chars: int) -> str:
    if chars <= 1:
        return ""
    return text if len(text) <= chars else text[:max(chars - 1, 0)] + "…"


@dataclass
class _Tile:
    request: GenerationRequest      # the plain request (a dropped tile is generated for its new place)
    gen_s: float | None
    created: str
    ident: str = ""                 # "#xxxxxx" from the cache file's name: the clip's own key
    chained: bool = False           # generated to continue something (shown with a ↪)


class SequencerView:
    """The Sequencer sub-tab. Reads SequencerLane on the Tk thread; redraws the timeline
    only when something it shows changed (refresh(), ~5 Hz) and moves the playhead on its
    own (update_playhead(), every poll)."""

    PX_PER_S = 36            # a 10 s block is 360 px wide
    LEFT = 10
    RULER_H = 18
    TRACK_Y = 22
    TRACK_H = 62
    TL_HEIGHT = 22 + 62 + 8
    TILE_W, TILE_H, TILE_GAP = 230, 50, 6
    DRAG_PX = 5              # a press moves this far before it counts as a drag

    def __init__(self, parent: ttk.Frame, seq: SequencerLane, theme: dict, *, collapsible: type,
                 on_play: Callable[[int], None], on_stop: Callable[[], None]) -> None:
        self.seq = seq
        self.t = theme
        self.on_play = on_play
        self.on_stop = on_stop
        self._layout: list[tuple[int, float, float]] = []     # (uid, x0, x1) in timeline order
        self._selected: int | None = None
        self._press: tuple[int, float] | None = None           # (uid, canvas x) of a press on a block
        self._drag_uid: int | None = None
        self._drop_index: int | None = None
        self._sig = None
        self._playhead = None
        self._tiles: list[_Tile] = []
        self._tile_layout: list[tuple[int, float, float, float, float]] = []
        self._tile_press: tuple[int, int, int] | None = None   # (tile index, x_root, y_root)
        self._ghost: tk.Toplevel | None = None
        self._library: list[CacheEntry] = []
        self._fonts: dict[str, tkfont.Font] = {}

        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        p = ttk.Frame(parent, style="Panel.TFrame")
        p.grid(row=0, column=0, sticky="nsew", pady=(10, 0))
        p.columnconfigure(0, weight=1)
        p.rowconfigure(7, weight=1)
        self.panel = p
        self._build_transport(p)
        self._build_timeline(p)
        self._build_prompt(p, collapsible)
        self._build_generated(p)
        self.refresh(force=True)

    # ---- layout ------------------------------------------------------------------------

    def _build_transport(self, p: ttk.Frame) -> None:
        bar = ttk.Frame(p, style="Panel.TFrame")
        bar.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 4))
        self.play_btn = ttk.Button(bar, text="▶ Play", style="Accent.TButton", command=lambda: self.on_play(0))
        self.play_btn.pack(side="left")
        self.continue_btn = ttk.Button(bar, text="⏭ Continue", command=self._on_continue)
        self.continue_btn.pack(side="left", padx=(6, 0))
        self.stop_btn = ttk.Button(bar, text="■ Stop", command=self.on_stop)
        self.stop_btn.pack(side="left", padx=(6, 0))
        self.auto_var = tk.BooleanVar(value=self.seq.auto_continue)
        ttk.Checkbutton(bar, text="Auto-continue when a motion ends", variable=self.auto_var,
                        command=self._on_settings).pack(side="left", padx=(14, 0))
        self.loop_var = tk.BooleanVar(value=self.seq.loop_sequence)
        ttk.Checkbutton(bar, text="Loop sequence", variable=self.loop_var,
                        command=self._on_settings).pack(side="left", padx=(10, 0))
        for text, cmd in (("Clear", self._on_clear), ("Load…", self._on_load), ("Save…", self._on_save)):
            ttk.Button(bar, text=text, style="Small.TButton", command=cmd).pack(side="right", padx=(4, 0))

    def _build_timeline(self, p: ttk.Frame) -> None:
        t = self.t
        frame = ttk.Frame(p, style="Panel.TFrame")
        frame.grid(row=1, column=0, sticky="ew", padx=8)
        c = tk.Canvas(frame, height=self.TL_HEIGHT, bg=t["input"], highlightthickness=1,
                      highlightbackground=t["border"], highlightcolor=t["dim"], takefocus=1)
        c.pack(fill="x")
        hs = ttk.Scrollbar(frame, orient="horizontal", command=c.xview)
        hs.pack(fill="x")
        c.configure(xscrollcommand=hs.set)
        c.bind("<ButtonPress-1>", self._tl_press)
        c.bind("<B1-Motion>", self._tl_motion)
        c.bind("<ButtonRelease-1>", self._tl_release)
        c.bind("<Double-1>", self._tl_double)
        c.bind("<Button-3>", self._tl_menu)
        c.bind("<Delete>", lambda _e: self._delete_selected())
        c.bind("<BackSpace>", lambda _e: self._delete_selected())
        c.bind("<MouseWheel>", lambda e: (c.xview_scroll(int(-e.delta / 120) * 3, "units"), "break")[1])
        c.bind("<Configure>", lambda _e: self.refresh(force=True))
        self.tl = c

        row = ttk.Frame(p, style="Panel.TFrame")
        row.grid(row=2, column=0, sticky="ew", padx=8, pady=(2, 6))
        self.status_lbl = tk.Label(row, text="", bg=t["panel"], fg=t["dim"], font=t["font_mono_bold"], anchor="w")
        self.status_lbl.pack(side="left", fill="x", expand=True)
        self.spark_dot = tk.Canvas(row, width=10, height=10, bg=t["panel"], highlightthickness=0)
        self._spark_oval = self.spark_dot.create_oval(1, 1, 9, 9, fill=t["dim"], outline="")
        self.spark_lbl = tk.Label(row, text="Spark: not checked yet", bg=t["panel"], fg=t["dim"], font=t["font_ui"])
        self.spark_lbl.pack(side="right")
        self.spark_dot.pack(side="right", padx=(8, 4))

    def _build_prompt(self, p: ttk.Frame, collapsible: type) -> None:
        group = ttk.LabelFrame(p, text="New block")
        group.grid(row=3, column=0, sticky="ew", padx=8, pady=(0, 4))
        body = ttk.Frame(group, style="Panel.TFrame")
        body.pack(fill="x", padx=8, pady=(6, 6))
        row = ttk.Frame(body, style="Panel.TFrame")
        row.pack(fill="x")
        self.prompt_var = tk.StringVar()
        entry = ttk.Entry(row, textvariable=self.prompt_var, font=("Segoe UI", 11))
        entry.pack(side="left", fill="x", expand=True, ipady=3)
        entry.bind("<Return>", lambda _e: self._on_send())
        self.prompt_entry = entry
        ttk.Label(row, text="Duration (s)", style="Body.TLabel").pack(side="left", padx=(10, 4))
        self.seconds_var = tk.DoubleVar(value=contract.DEFAULT_SECONDS)
        ttk.Spinbox(row, from_=0.5, to=contract.MAX_SECONDS, increment=0.5, width=5,
                    textvariable=self.seconds_var).pack(side="left")
        ttk.Button(row, text="Send to timeline", style="Accent.TButton", command=self._on_send).pack(
            side="left", padx=(8, 0))
        self.msg = ttk.Label(body, text=f"appends a block; nothing is generated until Play · max "
                                        f"{contract.MAX_SECONDS:g} s · inline /s /t /seed work too",
                             style="Dim.TLabel")
        self.msg.pack(fill="x", pady=(2, 0))

        section = collapsible(body, "Advanced", start_expanded=False)
        section.pack(fill="x", pady=(2, 0))
        adv = section.body
        r1 = ttk.Frame(adv, style="Panel.TFrame")
        r1.pack(fill="x", pady=2)
        ttk.Label(r1, text="Denoising steps", style="Body.TLabel").pack(side="left")
        self.steps_var = tk.IntVar(value=contract.DEFAULT_STEPS)
        ttk.Spinbox(r1, from_=1, to=1000, increment=1, width=6, textvariable=self.steps_var).pack(
            side="left", padx=(6, 0))
        ttk.Label(r1, text=f"default {contract.DEFAULT_STEPS}", style="Dim.TLabel").pack(side="left", padx=(6, 18))
        ttk.Label(r1, text="Seed", style="Body.TLabel").pack(side="left")
        self.seed_var = tk.StringVar(value=str(DEFAULT_SEED))
        self.seed_entry = ttk.Entry(r1, textvariable=self.seed_var, width=10)
        self.seed_entry.pack(side="left", padx=(6, 0))
        self.seed_random_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(r1, text="random", variable=self.seed_random_var, command=lambda: self.seed_entry.configure(
            state="disabled" if self.seed_random_var.get() else "normal")).pack(side="left", padx=(6, 0))
        ttk.Label(r1, text=f"default {DEFAULT_SEED}: the same prompt is the same clip (a cache hit)",
                  style="Dim.TLabel").pack(side="left", padx=(6, 0))
        self.stay_var = tk.BooleanVar(value=self.seq.stay_in_place)
        ttk.Checkbutton(adv, text="Stay in place: no horizontal root motion (from the next block on)",
                        variable=self.stay_var, command=self._on_settings).pack(anchor="w", pady=(2, 0))
        ttk.Label(adv, text="Spark URL, cache, send settings: Queue › Advanced (shared)",
                  style="Dim.TLabel").pack(anchor="w")

    def _build_generated(self, p: ttk.Frame) -> None:
        t = self.t
        head = ttk.Frame(p, style="Panel.TFrame")
        head.grid(row=6, column=0, sticky="ew", padx=8, pady=(4, 2))
        ttk.Label(head, text="Generated motion", style="Header.TLabel").pack(side="left")
        ttk.Label(head, text="  drag into the timeline · double-click appends", style="Dim.TLabel").pack(side="left")
        self.filter_var = tk.StringVar()
        self.filter_var.trace_add("write", lambda *_: self._layout_tiles())
        ttk.Entry(head, textvariable=self.filter_var, width=22).pack(side="right")
        ttk.Label(head, text="filter", style="Dim.TLabel").pack(side="right", padx=(0, 4))
        self.count_lbl = ttk.Label(head, text="", style="Dim.TLabel")
        self.count_lbl.pack(side="right", padx=(0, 12))

        frame = ttk.Frame(p, style="Panel.TFrame")
        frame.grid(row=7, column=0, sticky="nsew", padx=8, pady=(0, 8))
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        c = tk.Canvas(frame, bg=t["panel"], highlightthickness=1, highlightbackground=t["border"])
        c.grid(row=0, column=0, sticky="nsew")
        vs = ttk.Scrollbar(frame, orient="vertical", command=c.yview)
        vs.grid(row=0, column=1, sticky="ns")
        c.configure(yscrollcommand=vs.set)
        c.bind("<Configure>", lambda _e: self._layout_tiles())
        c.bind("<ButtonPress-1>", self._tile_down)
        c.bind("<B1-Motion>", self._tile_motion)
        c.bind("<ButtonRelease-1>", self._tile_up)
        c.bind("<Double-1>", self._tile_double)
        c.bind("<MouseWheel>", lambda e: (c.yview_scroll(int(-e.delta / 120), "units"), "break")[1])
        self.lib = c

    # ---- prompt / settings / transport handlers ------------------------------------------

    def _on_send(self) -> None:
        line = self.prompt_var.get().strip()
        if not line:
            return
        try:
            seed = "random" if self.seed_random_var.get() else int(self.seed_var.get())
            req = parse_prompt(line, float(self.seconds_var.get()), int(self.steps_var.get()), seed,
                               contract.DEFAULT_MODEL)
        except (ValueError, tk.TclError) as e:
            self.message(f"✗ {e}", error=True)
            return
        block = self.seq.add(req)
        self._selected = block.uid
        self.prompt_var.set("")
        self.message(f"→ {block.ident} {req.prompt!r} · {block.duration_s:g} s · seed {req.seed} · "
                     f"{req.steps} steps" + ("" if self.seq.active else " · generated on Play"))
        self.refresh(force=True)
        self._reveal_x(self._layout[-1][2] if self._layout else 0)

    def _on_settings(self) -> None:
        self.seq.auto_continue = bool(self.auto_var.get())
        self.seq.loop_sequence = bool(self.loop_var.get())
        self.seq.stay_in_place = bool(self.stay_var.get())
        self.seq.tick()
        self.refresh(force=True)

    def _on_continue(self) -> None:
        if self.seq.continue_() == "end":
            self.on_stop()
        self.refresh(force=True)

    def _on_clear(self) -> None:
        if self.seq.active:
            self.message("✗ Stop the sequence before clearing it", error=True)
            return
        self.seq.clear()
        self._selected = None
        self.refresh(force=True)

    def _on_save(self) -> None:
        if not self.seq.blocks:
            self.message("✗ nothing to save: the timeline is empty", error=True)
            return
        DEFAULT_SEQUENCE_DIR.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Save the sequence", initialdir=str(DEFAULT_SEQUENCE_DIR), defaultextension=".json",
            filetypes=[("Sequence", "*.json")])
        if not path:
            return
        try:
            Path(path).write_text(json.dumps(self.seq.to_json(), indent=2), encoding="utf-8")
        except OSError as e:
            self.message(f"✗ could not save: {e}", error=True)
            return
        self.message(f"saved {len(self.seq.blocks)} blocks to {Path(path).name}")

    def _on_load(self) -> None:
        if self.seq.active:
            self.message("✗ Stop the sequence before loading another", error=True)
            return
        path = filedialog.askopenfilename(
            title="Load a sequence",
            initialdir=str(DEFAULT_SEQUENCE_DIR if DEFAULT_SEQUENCE_DIR.is_dir() else MODULE_ROOT),
            filetypes=[("Sequence", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.seq.load_json(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError) as e:     # json.JSONDecodeError is a ValueError
            self.message(f"✗ could not load {Path(path).name}: {e}", error=True)
            return
        self.auto_var.set(self.seq.auto_continue)
        self.loop_var.set(self.seq.loop_sequence)
        self.stay_var.set(self.seq.stay_in_place)
        self._selected = None
        self.message(f"loaded {len(self.seq.blocks)} blocks from {Path(path).name} · generated on Play "
                     f"(cached clips need no Spark)")
        self.refresh(force=True)
        self.tl.xview_moveto(0)

    def message(self, text: str, error: bool = False) -> None:
        self.msg.configure(text=text, foreground=self.t["error"] if error else self.t["dim"])

    def set_spark(self, colour: str, text: str) -> None:
        self.spark_dot.itemconfigure(self._spark_oval, fill=colour)
        self.spark_lbl.configure(text=_elide(text, 70), fg=colour if colour == self.t["error"] else self.t["dim"])

    # ---- timeline: drawing -------------------------------------------------------------

    def _block_colours(self, b: Block) -> tuple[str, str, int, str]:
        """fill, outline, outline width, dash ('' = solid)"""
        t = self.t
        if b.uid == self.seq.playing_uid and self.seq.active:
            return t["accent_dim"], t["accent"], 3, ""
        outline_w = 2 if b.uid == self._selected else 1
        sel = t["fg"] if b.uid == self._selected else None
        if b.state == READY:
            return t["accent_dim"], sel or t["accent_dim"], outline_w, ""
        if b.state == GENERATING:
            return t["panel"], sel or t["warn"], outline_w, ""
        if b.state == FAILED:
            return t["panel"], sel or t["error"], outline_w, ""
        return t["panel"], sel or t["dim"], outline_w, "-"

    def _state_text(self, b: Block, now: float) -> tuple[str, str]:
        t, seq = self.t, self.seq
        if seq.active and b.uid == seq.playing_uid:
            return "▶ on air", t["accent"]
        if b.state == GENERATING:
            return f"generating… {now - (b.started_at or now):.1f} s", t["warn"]
        if b.state == FAILED:
            return f"✗ {b.error}", t["error"]
        if b.state == READY:
            gen = f"{b.gen_s:.1f} s gen · {b.source}" if b.gen_s is not None else (b.source or "ready")
            if seq.active and b.uid == seq.pending_uid:
                return f"next · {gen}", t["fg"]
            return gen, t["dim"]
        return ("waiting" if seq.active else "not generated"), t["dim"]

    def _signature(self, now: float):
        seq = self.seq
        return (tuple((b.uid, b.state, b.version, b.uid == seq.pending_uid,
                       int((now - b.started_at) * 2) if b.state == GENERATING and b.started_at else 0)
                      for b in seq.blocks),
                seq.playing_uid, seq.active, seq.started, self._selected, self._drag_uid, self._drop_index,
                self.tl.winfo_width())

    def refresh(self, force: bool = False) -> None:
        """~5 Hz from gui.py, and after every change here."""
        now = time.perf_counter()
        self._render_status(now)
        sig = self._signature(now)
        if force or sig != self._sig:
            self._sig = sig
            self._redraw(now)
        self.update_playhead()

    def _redraw(self, now: float) -> None:
        c, t = self.tl, self.t
        c.delete("all")
        self._layout = []
        blocks = self.seq.blocks
        total = sum(b.duration_s for b in blocks)
        width = max(int(self.LEFT + total * self.PX_PER_S + 240), c.winfo_width())
        c.configure(scrollregion=(0, 0, width, self.TL_HEIGHT))
        for s in range(0, int(width / self.PX_PER_S) + 1):
            x = self.LEFT + s * self.PX_PER_S
            major = s % 5 == 0
            c.create_line(x, self.RULER_H - (7 if major else 3), x, self.RULER_H,
                          fill=t["dim"] if major else t["border"])
            if major:
                c.create_text(x + 3, 1, text=f"{s} s", anchor="nw", fill=t["dim"], font=("Consolas", 8))
        y0, y1 = self.TRACK_Y, self.TRACK_Y + self.TRACK_H
        if not blocks:
            c.create_text(self.LEFT + 12, (y0 + y1) / 2, anchor="w", fill=t["dim"], font=t["font_ui"],
                          text="Empty timeline: send a prompt below, or drag a generated block here.")
        x = float(self.LEFT)
        for b in blocks:
            w = b.duration_s * self.PX_PER_S
            x0, x1 = x, x + w - 3
            fill, outline, ow, dash = self._block_colours(b)
            c.create_rectangle(x0, y0, x1, y1, fill=fill, outline=outline, width=ow, dash=dash,
                               stipple="gray50" if b.uid == self._drag_uid else "")
            room = x1 - x0 - 10
            c.create_text(x0 + 6, y0 + 4, anchor="nw", text=self._fit(b.title, "font_header", room), fill=t["fg"],
                          font=t["font_header"])
            c.create_text(x0 + 6, y0 + 23, anchor="nw", fill=t["accent"] if b.state == READY else t["dim"],
                          font=t["font_mono"], text=self._fit(f"{b.ident} · {b.duration_s:g} s · seed "
                                                              f"{b.request.seed}", "font_mono", room))
            text, colour = self._state_text(b, now)
            c.create_text(x0 + 6, y0 + 41, anchor="nw", text=self._fit(text, "font_ui", room), fill=colour,
                          font=t["font_ui"])
            self._layout.append((b.uid, x0, x + w))
            x += w
        if self._drop_index is not None:
            xi = self._boundary_x(self._drop_index)
            c.create_line(xi - 1, y0 - 5, xi - 1, y1 + 5, fill=t["warn"], width=3)
        self._playhead = c.create_line(-10, y0 - 4, -10, y1 + 4, fill=t["accent"], width=2)

    def _fit(self, text: str, font_key: str, px: float) -> str:
        """`text`, cut with an ellipsis to fit `px` pixels in that font (canvas text is not
        clipped to its block, so it must never run into the next one)."""
        font = self._fonts.get(font_key)
        if font is None:
            font = self._fonts[font_key] = tkfont.Font(root=self.tl, font=self.t[font_key])
        if font.measure(text) <= px:
            return text
        lo, hi = 0, len(text)            # the longest prefix that fits with the ellipsis
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if font.measure(text[:mid] + "…") <= px:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo] + "…" if lo else ""

    def _boundary_x(self, index: int) -> float:
        if not self._layout:
            return float(self.LEFT)
        if index <= 0:
            return self._layout[0][1]
        return self._layout[min(index, len(self._layout)) - 1][2]

    def update_playhead(self) -> None:
        """Every GUI poll (~30 Hz) while the Sequencer shows: only the playhead moves."""
        if self._playhead is None:
            return
        x = self._playhead_x()
        y0, y1 = self.TRACK_Y - 4, self.TRACK_Y + self.TRACK_H + 4
        if x is None:
            self.tl.coords(self._playhead, -10, y0, -10, y1)
            return
        self.tl.coords(self._playhead, x, y0, x, y1)
        if self._drag_uid is None and self._ghost is None:
            left, right = self.tl.canvasx(0), self.tl.canvasx(self.tl.winfo_width())
            if not left <= x <= right:
                self._scroll_to_x(x - 40)

    def _playhead_x(self) -> float | None:
        seq = self.seq
        player = seq.procedural.player
        block = seq.playing_block() if seq.active else None
        if block is None or player is None or player.current is None:
            return None
        span = next((s for s in self._layout if s[0] == block.uid), None)
        if span is None:
            return None
        dur = player.current.motion.duration_s
        t = (time.perf_counter() - seq.playing_since) * seq.playing_speed
        t = t % dur if dur > 0 else 0.0
        return span[1] + t * self.PX_PER_S

    def _scroll_to_x(self, x: float) -> None:
        region = self.tl.cget("scrollregion").split()
        width = float(region[2]) if len(region) == 4 else 0.0
        if width > 0:
            self.tl.xview_moveto(max(0.0, x / width))

    def _reveal_x(self, x: float) -> None:
        """Scroll just enough that canvas x is in view (at the right edge if it was off)."""
        left, right = self.tl.canvasx(0), self.tl.canvasx(self.tl.winfo_width())
        if not left <= x <= right:
            self._scroll_to_x(x - self.tl.winfo_width() + 40)

    def _render_status(self, now: float) -> None:
        seq, t = self.seq, self.t
        n = len(seq.blocks)
        total = sum(b.duration_s for b in seq.blocks)
        head = f"{n} block{'' if n == 1 else 's'} · {total:.1f} s"
        if not seq.active:
            text = (f"■ sequence ended - Unreal holds the last frame · {head}" if seq.finished
                    else f"■ stopped · {head}")
            colour = t["dim"]
        elif not seq.started:
            first = seq.next_block()
            text = ("… nothing playable on the timeline" if first is None else
                    f"… {'generating' if first.state == GENERATING else 'waiting for'} the first block "
                    f"{first.ident}")
            colour = t["warn"]
        else:
            cur = seq.playing_block()
            idx = seq.index_of(seq.playing_uid)
            player = seq.procedural.player
            passes = player.passes + 1 if player is not None else 1
            text = (f"▶ {idx + 1}/{n} {cur.ident} · pass {passes}" if cur is not None and idx is not None
                    else "▶ (a deleted block) plays its pass out")
            nxt = seq.next_block()
            if nxt is None:
                text += (" · last block: plays once, then holds" if seq.auto_continue
                         else " · last block: loops; Continue ends the sequence")
            elif nxt.uid == seq.playing_uid:
                text += " · loops (the only playable block)"
            elif nxt.state != READY:
                text += f" · next {nxt.ident} is {nxt.state} - this block loops until it is ready"
            elif seq.continue_requested:
                text += f" · cutting to {nxt.ident}"
            elif seq.auto_continue:
                text += f" · next {nxt.ident} at the end of this pass"
            else:
                text += f" · loops until Continue → {nxt.ident}"
            colour = t["accent"]
        self.status_lbl.configure(text=text, fg=colour)
        self.play_btn.configure(state="normal" if n else "disabled")
        self.continue_btn.configure(state="normal" if seq.active and seq.started else "disabled")
        self.stop_btn.configure(state="normal" if seq.active else "disabled")

    # ---- timeline: mouse ---------------------------------------------------------------

    def _hit(self, x: float) -> int | None:
        return next((uid for uid, x0, x1 in self._layout if x0 <= x < x1), None)

    def _insert_index(self, x: float) -> int:
        """Where a drop at canvas x lands, counted over all blocks: before the first block
        whose middle is to the right of x."""
        return next((i for i, (_u, x0, x1) in enumerate(self._layout) if x < (x0 + x1) / 2), len(self._layout))

    def _tl_press(self, e) -> None:
        self.tl.focus_set()
        x = self.tl.canvasx(e.x)
        uid = self._hit(x)
        self._selected = uid
        self._press = (uid, x) if uid is not None else None
        self.refresh(force=True)

    def _tl_motion(self, e) -> None:
        if self._press is None:
            return
        x = self.tl.canvasx(e.x)
        if self._drag_uid is None and abs(x - self._press[1]) < self.DRAG_PX:
            return
        self._drag_uid = self._press[0]
        self._drop_index = self._insert_index(x)
        self.refresh()

    def _tl_release(self, _e) -> None:
        uid, index = self._drag_uid, self._drop_index
        self._press = self._drag_uid = self._drop_index = None
        if uid is not None and index is not None:
            src = self.seq.index_of(uid)
            if src is not None:
                self.seq.move(uid, index - 1 if src < index else index)
        self.refresh(force=True)

    def _tl_double(self, e) -> None:
        block = self.seq.find(self._hit(self.tl.canvasx(e.x)))
        if block is not None:
            self._edit_dialog(block)

    def _tl_menu(self, e) -> None:
        uid = self._hit(self.tl.canvasx(e.x))
        if uid is None:
            return
        self._selected = uid
        self.refresh(force=True)
        block = self.seq.find(uid)
        t = self.t
        menu = tk.Menu(self.tl, tearoff=0, bg=t["panel"], fg=t["fg"], activebackground=t["border"],
                       activeforeground=t["fg"])
        menu.add_command(label=f"▶ Play from {block.ident}", command=lambda: self.on_play(self.seq.index_of(uid) or 0))
        menu.add_command(label="Edit…", command=lambda: self._edit_dialog(block))
        if block.state == FAILED:
            menu.add_command(label="Retry", command=lambda: (self.seq.retry(uid), self.refresh(force=True)))
        menu.add_separator()
        menu.add_command(label="Delete", command=self._delete_selected)
        menu.tk_popup(e.x_root, e.y_root)

    def _delete_selected(self) -> None:
        if self._selected is not None:
            self.seq.remove(self._selected)
            self._selected = None
            self.refresh(force=True)

    def _edit_dialog(self, block: Block) -> None:
        t = self.t
        top = tk.Toplevel(self.tl)
        top.title(f"Edit block {block.ident}")
        top.configure(bg=t["panel"])
        top.transient(self.tl.winfo_toplevel())
        top.resizable(False, False)
        body = ttk.Frame(top, style="Panel.TFrame")
        body.pack(fill="both", expand=True, padx=12, pady=12)
        req = block.request
        fields = (("Prompt", tk.StringVar(value=req.prompt), 48),
                  ("Duration (s)", tk.StringVar(value=f"{req.num_frames / contract.KIMODO_FPS:g}"), 8),
                  ("Denoising steps", tk.StringVar(value=str(req.steps)), 8),
                  ("Seed (or random)", tk.StringVar(value=str(req.seed)), 12))
        for r, (label, var, width) in enumerate(fields):
            ttk.Label(body, text=label, style="Body.TLabel").grid(row=r, column=0, sticky="w", pady=2)
            ent = ttk.Entry(body, textvariable=var, width=width)
            ent.grid(row=r, column=1, sticky="w", padx=(8, 0), pady=2)
            if r == 0:
                ent.focus_set()
        err = ttk.Label(body, text="a changed block is generated again", style="Dim.TLabel")
        err.grid(row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))

        def ok(_e=None) -> None:
            try:
                new = GenerationRequest.build(fields[0][1].get(), seed=parse_seed(fields[3][1].get().strip()),
                                              seconds=float(fields[1][1].get()), steps=int(fields[2][1].get()),
                                              model=req.model)
            except ValueError as e:
                err.configure(text=f"✗ {e}", foreground=t["error"])
                return
            self.seq.edit(block.uid, new)
            top.destroy()
            self.refresh(force=True)

        btns = ttk.Frame(body, style="Panel.TFrame")
        btns.grid(row=5, column=0, columnspan=2, sticky="e", pady=(8, 0))
        ttk.Button(btns, text="Cancel", command=top.destroy).pack(side="right")
        ttk.Button(btns, text="OK", style="Accent.TButton", command=ok).pack(side="right", padx=(0, 6))
        top.bind("<Return>", ok)
        top.bind("<Escape>", lambda _e: top.destroy())
        top.grab_set()

    # ---- generated motion: the cache as blocks -------------------------------------------

    def set_library(self, entries: list[CacheEntry]) -> None:
        """From gui.py's library loader (newest first). Clips whose meta cannot be turned back
        into a request are left out: they could not be cache hits."""
        self._library = entries
        tiles = []
        for e in entries:
            try:
                req = request_from_dict(e.meta)
            except ValueError:
                continue
            gen = e.meta.get("generation_s")
            key = e.path.stem.rsplit("__", 1)[-1]
            chained = bool(e.meta.get("history_frames") or e.meta.get("closing_frames"))
            tiles.append(_Tile(req, gen if isinstance(gen, (int, float)) else None, str(e.meta.get("created") or ""),
                               "#" + key[:6], chained))
        self._tiles = tiles
        self._layout_tiles()

    def _visible_tiles(self) -> list[int]:
        f = self.filter_var.get().strip().lower()
        return [i for i, tile in enumerate(self._tiles)
                if not f or f in tile.request.prompt.lower() or f.lstrip("#") in tile.ident]

    def _layout_tiles(self) -> None:
        c, t = self.lib, self.t
        c.delete("all")
        self._tile_layout = []
        shown = self._visible_tiles()
        self.count_lbl.configure(text=f"{len(shown)} of {len(self._tiles)} clips")
        width = max(c.winfo_width(), self.TILE_W + 2 * self.TILE_GAP)
        cols = max(1, (width - self.TILE_GAP) // (self.TILE_W + self.TILE_GAP))
        if not self._tiles:
            c.create_text(12, 14, anchor="w", fill=t["dim"], font=t["font_ui"],
                          text="The cache is empty: clips appear here once they are generated.")
        for k, i in enumerate(shown):
            tile = self._tiles[i]
            r, col = divmod(k, cols)
            x0 = self.TILE_GAP + col * (self.TILE_W + self.TILE_GAP)
            y0 = self.TILE_GAP + r * (self.TILE_H + self.TILE_GAP)
            x1, y1 = x0 + self.TILE_W, y0 + self.TILE_H
            c.create_rectangle(x0, y0, x1, y1, fill=t["input"], outline=t["border"])
            req = tile.request
            c.create_text(x0 + 6, y0 + 4, anchor="nw", text=tile.ident + ("↪" if tile.chained else ""), fill=t["accent"], font=t["font_mono_bold"])
            c.create_text(x0 + 66, y0 + 4, anchor="nw", text=self._fit(req.prompt, "font_ui", self.TILE_W - 72),
                          fill=t["fg"], font=t["font_ui"])
            gen = f" · {tile.gen_s:.1f} s gen" if tile.gen_s is not None else ""
            c.create_text(x0 + 6, y0 + 22, anchor="nw", fill=t["dim"], font=t["font_ui"],
                          text=f"{req.num_frames / contract.KIMODO_FPS:g} s · seed {req.seed} · {req.steps} st{gen}")
            when = tile.created[5:16].replace("T", " ") if len(tile.created) >= 16 else ""
            if when:
                c.create_text(x0 + 6, y0 + 36, anchor="nw", text=when, fill=t["border"], font=("Segoe UI", 7))
            self._tile_layout.append((i, x0, y0, x1, y1))
        rows = (len(shown) + cols - 1) // cols
        c.configure(scrollregion=(0, 0, width, self.TILE_GAP + rows * (self.TILE_H + self.TILE_GAP)))

    def _tile_at(self, e) -> int | None:
        x, y = self.lib.canvasx(e.x), self.lib.canvasy(e.y)
        return next((i for i, x0, y0, x1, y1 in self._tile_layout if x0 <= x <= x1 and y0 <= y <= y1), None)

    def _tile_down(self, e) -> None:
        i = self._tile_at(e)
        self._tile_press = (i, e.x_root, e.y_root) if i is not None else None

    def _tile_motion(self, e) -> None:
        if self._tile_press is None:
            return
        i, x0, y0 = self._tile_press
        if self._ghost is None:
            if abs(e.x_root - x0) + abs(e.y_root - y0) < self.DRAG_PX:
                return
            # A small borderless window under the pointer: Tk has no drag and drop between
            # widgets of its own, so the drop target is found with winfo_containing.
            t = self.t
            g = tk.Toplevel(self.lib)
            g.overrideredirect(True)
            g.attributes("-topmost", True)
            tile = self._tiles[i]
            tk.Label(g, text=f"{tile.ident}  {_elide(tile.request.prompt, 30)}", bg=t["accent_dim"],
                     fg=t["fg"], font=t["font_ui"], padx=8, pady=4).pack()
            self._ghost = g
        self._ghost.geometry(f"+{e.x_root + 12}+{e.y_root + 8}")
        over = self.lib.winfo_containing(e.x_root, e.y_root)
        new = self._insert_index(self.tl.canvasx(e.x_root - self.tl.winfo_rootx())) if over is self.tl else None
        if new != self._drop_index:
            self._drop_index = new
            self.refresh()

    def _tile_up(self, e) -> None:
        press, ghost, index = self._tile_press, self._ghost, self._drop_index
        self._tile_press = self._ghost = self._drop_index = None
        if ghost is not None:
            ghost.destroy()
            if press is not None and index is not None and self.lib.winfo_containing(e.x_root, e.y_root) is self.tl:
                self._add_tile(press[0], index)
        self.refresh(force=True)

    def _tile_double(self, e) -> None:
        i = self._tile_at(e)
        if i is not None:
            self._add_tile(i, None)
            self.refresh(force=True)
            self._reveal_x(self._layout[-1][2] if self._layout else 0)

    def _add_tile(self, i: int, index: int | None) -> None:
        block = self.seq.add(self._tiles[i].request, index)
        self._selected = block.uid
        self.message(f"→ {block.ident} {block.title!r} from the cache"
                     + ("" if self.seq.active else " · loads on Play, no Spark needed"))
