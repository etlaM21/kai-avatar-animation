# Seamless motion queue: Kimodo segments chained by history constraints

**Status, 2026-12-14:** decisions answered by Malte (§6). Milestone 2 written (the Spark side:
`kimodo_chaining.py`, `/generate` with `history`/`closing`, contract v2, `seam_metrics.py`,
`tools/chain_offline.py`; offline check 8). Not yet run on the Spark.

The goal: prompts arrive while the character moves. Each prompt becomes one Kimodo
segment, and segments play back to back with no pop, jump, slide or heading snap at the
seams. The end of the latest segment is the start of the next generation: its last `N`
frames become full-body and end-effector constraints on frames `0..N-1` of an ordinary
single-prompt call. `multi_prompt` is never used. The Sequencer gets the same treatment:
when its timeline changes, every block whose predecessor changed is generated again, so
every seam stays continuous.

## 1. What the brief assumed, and what this repo actually has

| Brief | This repo | Consequence |
|---|---|---|
| Kimodo in WSL2 next to UE5 | Kimodo on the DGX Spark (GB10, aarch64, native Ubuntu), reached through an SSH tunnel; Unreal only gets packets from Windows `127.0.0.1` (invariant 6) | The generator is split in two. Constraint building and the model call run on the Spark. Buffer, scheduler and playback run on Windows. The WSL `ip route` note does not apply. |
| An OSC sender that streams SOMA frames to UE5 | No SOMA frames go to Unreal. Windows retargets onto Manny and sends `/kai/pose/Kai_ProceduralGen` on UDP 9001: 421 floats = `present` + 60 bones × (pos xyz cm + quat xyzw), parent-local, Manny component space. The head goes on Live Link Face, UDP 11111 (`head_rotation_to_curves`). The code is `remote_kimodo_service/player.py` `Sender` → `live_link/pose_osc.py`, `live_link/face.py` | The queue reuses `Sender` unchanged. No new schema and no SOMA on the wire. The pelvis carries world root motion; "stay in place" already exists as an option. |
| Control API (`/enqueue`, `/status`, …) and an OSC control address | The existing front ends already do this: the GUI's Prompt tab (Queue + Sequencer) and the `procedural_conductor` REPL; output goes through the existing `Sender` | **No new API, no new OSC stream** (Malte, 2026-12-14). The chained queue plugs in behind the existing front ends. |
| `motion_queue/` package, `scripts/run_queue.py`, unit tests | Lane-folder rule (procedural code goes in `procedural_animation/` or `remote_kimodo_service/`); one CLI, `procedural_conductor.py` ("don't add a parallel one"); tests are check scripts (`procedural_checks.py`, `tests\gui_checks.py`), no pytest | Same components, placed and named to fit (§3). The CLI gets flags instead of a new script. |
| `Kimodo-SOMA-RP-v1.2` | The service and contract use `Kimodo-SOMA-RP-v1.1` (in the Spark's HF cache). The installed Kimodo is `~/kimodo-src` at `1aece8c` (2026-07-13), patched locally for aarch64 | **Stays on v1.1** (Malte, 2026-12-14). v1.2 reached the registry after `1aece8c`. |
| Denoising steps 50 live / 100 offline | Default 33 (Malte, 2026-10-09: 2.0–2.1 s for 9 s on the GB10) | Keep 33 as the default, settable like today. |

**Kimodo installation not inspected.** Claude's read-only key (`~\.ssh\id_ed25519_spark`)
is not on this machine any more, so SSH asks for a password. The facts below were checked
against upstream source: `nv-tlabs/kimodo` at `1aece8c` (the installed commit) and at
`main` (`e1c219c`, 2026-10-15). `kimodo/model/kimodo_model.py` and `kimodo/constraints.py`
are identical in both. One read-only command on the Spark settles the rest (TODO, step 12).

## 2. Facts 1–9, re-checked

| # | Brief | Upstream source | Matters for |
|---|---|---|---|
| 1 | `model(prompt, num_frames, …)` | The parameter is **`prompts`** (plural). Full signature: `__call__(prompts, num_frames, num_denoising_steps, multi_prompt=False, constraint_lst=[], cfg_weight=[2.0,2.0], num_samples=None, cfg_type=None, return_numpy=False, first_heading_angle=None, num_transition_frames=5, post_processing=False, root_margin=0.04)`. A single `str` prompt with an `int` num_frames squeezes the batch dimension away. `from kimodo import load_model` exists on `main`; not checked at `1aece8c` (the service imports `kimodo.model.load_model`, which works) | Pass `[str]`, not `str`: with a `str`, kimodo 1.0.0 squeezes the batch and then post-processing asserts it (`kimodo_model.py:542` → `postprocess.py:214`, hit on the Spark 2026-12-14). Worked around in `kimodo_chaining.py`. |
| 2 | `model.fps` | `self.fps = denoiser.motion_rep.fps`. The value is not in the code; 30 measured on real output | Read it, never hard-code it. |
| 3 | ≤ 10 s, `N + new ≤ int(10·fps) − 1` | **No limit is enforced in Kimodo's code.** Our contract allows 300 frames | Enforce `N + new ≤ int(10·fps) − 1` = 299 ourselves, on both sides. A 9 s segment with N = 8 is 278 frames. |
| 4 | `_multiprompt` history | Confirmed: `FullBodyConstraintSet(skeleton, arange(N), posed_joints[:N], global_rot_mats[:N], smooth_root_pos[..., [0,2]][:N])` plus `EndEffectorConstraintSet(…, joint_names=["LeftHand","RightHand","LeftFoot","RightFoot"])`; `translate_2d(-smooth_root_2d[:, 0])` before, `+` after; `first_heading_angle = compute_heading_angle(posed_joints)[:, 0]` | Read only; we build the same thing from the dict path. Note: per the source comment, the full-body set constrains **positions** only. Rotations carry over through the end-effector set (hands and feet) and through the positions. |
| 5 | `from_dict` on `model.skeleton` (30 joints) | Confirmed: it reads `frame_indices`, `local_joints_rot` (axis-angle), `root_positions` and optionally `smooth_root_2d`; converts 77→30 only for `SOMASkeleton30`, then runs FK. `model.skeleton` is the 30-joint skeleton; `model.output_skeleton` the 77-joint one. `compute_heading_angle(posed_joints[B,T,J,3])` returns `[B, T]` in practice (its docstring says `[B]`), so take `[:, 0]`. `matrix_to_axis_angle` is in `kimodo/geometry.py` | Our NPZ has **global** rotations. Locals are `parent_globalᵀ · global` over `output_skeleton`'s parents, done on the Spark. |
| 6 | Flat `constraint_lst` for one sample | Confirmed | none |
| 7 | `post_processing=True` | Already on (invariant 11) | none |
| 8 | `TEXT_ENCODER_DEVICE=cpu`; a `kimodo_textencoder` service | `TEXT_ENCODER_DEVICE` was added in `191af10` (Apr 2026, before `1aece8c`). **There is no `kimodo_textencoder` package.** The remote encoder is `kimodo/model/text_encoder_api.py` (`TextEncoderAPI`, gradio), chosen by `TEXT_ENCODER_MODE=api\|local\|auto` and `TEXT_ENCODER_URL` (default `http://127.0.0.1:9550/`). `__call__` always encodes the text itself (`self.text_encoder(texts)`) | Support both through environment variables at service start. To time text encoding separately without a private API: wrap `model.text_encoder` on our instance in a timing proxy (the package is not modified). The GB10's 121 GB of unified memory makes CPU mode optional here. |
| 9 | "A person …", no periods inside | – | A prompt normaliser for queue and Sequencer prompts: inner periods become ", ". Prompts without periods keep their cache keys. |

Upstream bug, noted and not hit: in `_multiprompt`, `bs = num_samples` runs before the
`None → 1` default. That path is never called here.

## 3. Architecture

```
 Spark (stateless)                                  Windows                                              Unreal
┌─────────────────────────────────┐ HTTP  ┌──────────────────────────────────────────────────────┐ UDP ┌──────┐
│ kimodo_service.py               │◄─────►│ SegmentGenerator  (Spark | Mock | later Ardy)         │9001 │Manny │
│  POST /generate + "history"     │ NPZ   │   client → cache (chain key) → validate → retarget    │11111│ → MH │
│ kimodo_chaining.py (NEW)        │       │ TimelineBuffer  frames + retargeted, playhead, tail   │────►│      │
│  history → locals → from_dict   │       │ MotionScheduler  queue, append/interrupt, idle filler,│     └──────┘
│  → heading → model(N+new)       │       │                  latency estimate, ONE worker thread │
│  → +origin → drop N → NPZ v2    │       │ TimelinePlayer   60 Hz, monotonic clock, slerp across │
└─────────────────────────────────┘       │                  seams → Sender (existing encoders)   │
                                          │ control: the existing GUI (Queue, Sequencer) and REPL │
                                          └──────────────────────────────────────────────────────┘
```

**Why the service stays stateless.** Windows sends the history window with every request.
That is 8 frames: global rotations, root and smoothed root, about 25 KB, as a base64 NPZ.
- The Spark can vanish at any time, and the queue state survives that.
- The cache key can include the history, so a chained clip is cached exactly like any other (invariant 8).
- The service still knows nothing about Manny (invariant 5).

### Spark side (milestone 2)

- `remote_kimodo_service/kimodo_chaining.py`, new, the only file with the constraint logic:
  1. global → local rotations over `output_skeleton`'s parents;
  2. `origin = smooth_root_pos[0][x, z]`, subtracted from `root_positions` and `smooth_root_2d`;
  3. the dict → `FullBodyConstraintSet.from_dict(model.skeleton, d)` and `EndEffectorConstraintSet.from_dict(…, joint_names=[hands, feet])`;
  4. `first_heading_angle` from the full-body set's `global_joints_positions[None]`;
  5. `model(prompt, N + n_new, …, post_processing=True, return_numpy=True)`;
  6. `+ origin` on the XZ of `root_positions`, `smooth_root_pos` and `posed_joints`;
  7. return the N overlap frames **and** the new frames, so Windows can measure the overlap error, then drop the overlap.
- `kimodo_service.py`: the reserved `first_frame` field becomes `history` (the 501 goes away), plus `history_frames`, `cfg_weight` and `cfg_type`. It logs text-encoding, denoising and post-processing times separately.
- `kimodo_contract.py` → version 2:
  - The NPZ gains `smooth_root_pos`, needed for the next history, and `overlap_frames`.
  - The request gains the history. Its cache key includes the SHA-256 of the history arrays (float32 bytes) and N.
  - Version 1 clips stay readable and playable, but cannot be a predecessor: they have no smoothed root.
- `remote_kimodo_service/tools/chain_offline.py`, run on the Spark by Malte (Claude may not start GPU work there):
  - chains 4 prompts through history constraints, and also generates them independently as the baseline;
  - writes NPZ, writes BVH through Kimodo's own `save_motion_bvh`, prints the seam metrics.
  - This run decides whether step 7 of the brief (blending the first new frames toward the history) is needed at all.

### Windows side (milestone 3)

| Brief | Here | What |
|---|---|---|
| `generator.py` | `remote_kimodo_service/segment_generator.py` | `generate(request, history: FrameBlock \| None) -> FrameBlock`. `SparkSegmentGenerator` = client + cache + adapter + retarget, with a history. `MockSegmentGenerator` = synthetic, smooth, correctly shaped SOMA77 motion that continues its history exactly, with configurable latency and failures. An `ArdySegmentGenerator` can drop in later. `fake_kimodo_server.py` learns `history` too |
| `buffer.py` | `remote_kimodo_service/timeline.py` | `FrameBlock` (numpy dataclass: SOMA arrays + the retargeted frames + segment meta), `TimelineBuffer` (absolute frame indices; append, `truncate_after`, `history_window`, trimming of old history) |
| `scheduler.py` | `remote_kimodo_service/motion_scheduler.py` | queue, `append` / `interrupt`, idle filler under `low_water_seconds`, latency estimate (moving average of real fetch times → `safety_frames = ceil(est·fps) + margin`), one worker thread, a lock on the buffer |
| `playback.py` | `TimelinePlayer` in `player.py` | 60 Hz like `LoopPlayer` (the brief's `model.fps` clock would halve the send rate), scheduled against `perf_counter` (absolute ticks, drift-free), slerp **across** segment boundaries, never waits on generation; mute and held frame as in `LoopPlayer` |
| `sinks.py` | `Sender` (unchanged) + `RecorderSink` | the recorder writes the played timeline as NPZ (SOMA + Manny); BVH comes from the Spark tool (Windows has no Kimodo exporter) |
| seam logging | `remote_kimodo_service/seam_metrics.py` | numpy only, used by the tool, the logs and the checks: per junction, joint and root speed against the in-segment median (warning at 2×), the largest joint jump in cm, the heading change |
| `config.py` | `MotionQueueConfig` dataclass in `motion_scheduler.py` | N (default 8, range 1–10), steps, cfg, post-processing, low water, safety margin, idle prompt, seed, targets |
| `run_queue.py` | flags on `procedural_conductor.py` | `--mock`, `--record file.npz`, `--demo` (scripted prompt list); `--dry-run` exists already |
| `api.py` | none (Malte, 2026-12-14) | the GUI and the REPL are the control surface; `/i` in the REPL and an Interrupt button in the Queue for `mode=interrupt` |

**Interrupt, precisely.**
1. The cut is `playhead + safety_frames`, taken when the request goes out.
2. The unplayed future is dropped only when the new segment **arrives** and the playhead is still before the cut. Until then the old buffer keeps playing, so there is never a gap.
3. If the playhead has already passed the cut, the result is discarded, never spliced: it was conditioned on frames that have since played. The request goes out again with a later cut, the latency estimate goes up, and a warning is logged.

**Starvation.** The idle filler should prevent it. If the buffer still runs dry (the Spark is down and nothing is cached), the last segment hard-cut loops, as today, with a warning. A frozen pose is never sent.

**Stay in place, root motion.** The default stays as now: world root motion passes through. Today's "stay in place" pins each clip to its own first frame, which would jump at every seam. It becomes one anchor per session: either the first frame of the session, or a slowly following anchor. **Decision 4.**

### Sequencer: regenerate when the timeline changes (milestone 5b)

- **Chain key.** A block's key = `hash(request, predecessor's chain key, N)`. The first block has no predecessor. The block ID `#xxxxxx` is this key, so it is known before anything is generated. **This changes the rule "the same clip has the same ID everywhere"**: the same prompt now has a different ID behind a different predecessor, because it is a different motion.
- **Invalidation.** Move, insert, delete, edit or retry marks every block from the first affected position onward as stale. Stale blocks are generated again in timeline order, strictly one after another (block k needs block k−1's frames). A chain that existed before is a cache hit, so undoing a move costs nothing.
- **Playing while editing.** The block on air is never replaced. The block after it is generated from the on-air block's real tail. If it is not ready when the on-air block ends, an idle continuation (chained, the block's own prompt or the idle prompt) bridges the gap, never a hard loop. The scheduler generates ahead, so with ~2–3 s per segment this should be rare.
- **Generated motion tiles.** A tile dropped into the timeline is a cache hit only at position 0, or behind the predecessor it was generated after. Anywhere else, its prompt, seed and length are generated again, chained.
- **Save / Load.** The JSON keeps the blocks' requests. The chain keys follow from the order, so a loaded sequence is a full cache hit.
- **Seamless loops, both modes** (Malte, 2026-12-14). A *closing* block gets a second
  constraint: its last N frames must equal a *target* window. A chained clip comes back
  without its history overlap and ends with the target frames, so after its last frame
  comes whatever followed the target.
  - **Auto-continue on + loop sequence:** the last block closes onto block 1's first N
    frames. Block 1 plays from frame 0 the first time and from frame N after each wrap.
  - **Auto-continue off:** every block closes onto its own start window (the history it was
    generated from), so its loop wraps seamlessly onto its own frame 0. Block 1 has no history: it is generated
    once plainly, and its first N frames become its start and target window (one extra
    generation). Since every block ends where it started, the next block starts from that
    same window: in this mode **every block starts and ends in the same "home" pose and
    spot**, so Continue - and the wrap from the last block to block 1 - are seamless too.
  - **Continue** takes effect at the end of the current pass (that is the seamless point);
    an immediate cut mid-block could only be a hard cut.
  - The target is in world coordinates: a closing block has to bring the character back to
    the target's position and heading. Travelling prompts walk back.
  - Toggling auto-continue changes every block's chain key (closing or not), so the blocks
    are generated again; switching back is a cache hit.

## 4. Checks (offline, no GPU)

- `procedural_checks.py` §8, the mock:
  - append and interrupt ordering; no gap and no duplicated frame (absolute indices played = contiguous);
  - the idle filler starts at low water;
  - the cut follows the latency estimate, and a late result is discarded and re-requested;
  - 200 fast enqueues from 8 threads;
  - `posed_joints` continuous across every seam (seam metrics under threshold);
  - the cache key includes the history.
- Contract v2: unpack, refusal of malformed history, and v1 clips still readable.
- `procedural_checks.py` §9, the integration check. It is skipped when `/health` does not answer: the same 3 prompts, chained and independent, compared by seam metrics; both saved for viewing.
- `tests\gui_checks.py` check 8: Sequencer invalidation after move, edit and delete; the chain key; the bridge while the next block is generating; the on-air block untouched.
- Existing: all 57 procedural checks and 52 GUI checks keep passing.

## 5. Milestones, adapted

1. **This document.**
2. The Spark side: `kimodo_chaining.py`, service `history`, contract v2, `chain_offline.py`. Malte runs the tool on the Spark; Claude reads the output.
3. Windows: timeline, mock generator, scheduler, `TimelinePlayer`, seam metrics, checks §8.
4. The real Spark in the loop (through the tunnel), `RecorderSink`, latency measured, check §9.
5. The existing front ends on the timeline engine: the REPL, the Queue (append/interrupt) and
   the Sequencer (§3); live test in Unreal on `Kai_ProceduralGen` through the existing `Sender`.
6. Docs: README, CLAUDE.md, `mirroring\README.md` §9, `remote_kimodo_service\README.md`, TODO.md (tuning N, steps, safety margin; limits).

## 6. Decisions (Malte, 2026-12-14)

1. **Model:** stay on `Kimodo-SOMA-RP-v1.1`.
2. **Control:** no new API or OSC stream; the existing GUI, REPL and `Sender` are the setup.
3. **Sequencer:** loops are seamless in both modes (§3): loop sequence closes the last block
   onto block 1; auto-continue off closes every block onto its own start.
4. **Stay in place across seams:** ignored for now.
5. **Spark:** the service change (`kimodo_service.py`, `kimodo_chaining.py`, contract v2) is
   written here; Malte pulls it onto the Spark and restarts the service. Claude needs no SSH.
