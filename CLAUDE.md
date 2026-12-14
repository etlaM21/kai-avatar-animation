# project_kaspar — MediaPipe + generated motion → Unreal Engine

Real-time markerless mocap and generated motion, both driving the UE5 Mannequin
(Manny) through a custom Live Link source, and from there a MetaHuman.

Two motion lanes, one seam:

- **Live lane (done):** webcam → MediaPipe → `pose_solver` → OSC 9001 / UDP 11111.
- **Procedural lane (Phase 1 working, 2026-10-07):** a prompt typed on Windows → NVIDIA
  Kimodo on the DGX Spark → NPZ clip → cache + retarget on Windows → the same OSC 9001 /
  UDP 11111 encoders → Manny → MetaHuman. Verified driving the MetaHuman (`55a284d`).
- **One GUI for both (2026-10-09):** `gui.py` (module root since 2026-10-16), a Tracking tab and a Prompt tab;
  since 2026-10-16 both lanes run and send at once, each muted from a shared status
  report (see "gui.py"). Since 2026-12-09 the Prompt tab has two sub-tabs, **Queue** and
  **Sequencer** (a timeline of prompts, `gui_sequencer.py`; branch `feat/prompt-sequencer`).

The documents, and what each one is for:

| File | What |
|---|---|
| `README.md` | The overview for a newcomer: what this is, how to run it, the Unreal setup that works (Play mode), what was found out |
| `mirroring\README.md` | How both lanes work, in full detail (§2–8 live lane, §6 the MetaHuman setup, §9 generated-motion lane) |
| `UnityMediaPipePose_Findings.md` | How another project gets root translation from MediaPipe (PnP), measured on our recordings (§7); the basis of the root translation |
| `docs\procedural-animation.md` | Research and plan for generated motion (Kimodo vs ARDY, retarget math, phases) |
| `docs\remote-kimodo-streaming.md` | Network analysis for reaching the Spark |
| `remote_kimodo_service\README.md` | Operator's guide: start the service, the tunnel, play |
| `_old\README.md` | What was archived on 2026-10-09, and what replaced each piece |
| `TODO.md` | Malte's open steps, with the exact commands to run |
| `REA_FINDINGS.md` | Reverse-engineering notes on Dollars MONO's solver (2026-10-11); distilled in "Lessons from Dollars MONO" |
| this file | The working guide: how to run things, what is load-bearing, what must not be re-broken, what is open |

## Working agreement

- **Verify names before relying on them.** Module, class and function names for the
  `procedural_animation/` and `remote_kimodo_service/` packages are not recorded in
  this file on purpose; read the code.
  Where this file and the code disagree, the code wins. Then fix this file.
- **Architecture first.** For anything new in the procedural lane (service, client,
  CLI), propose the design and wait for Malte's approval before writing code.
- **Measure, don't guess** (see Code standards).

## Environment

Windows / PowerShell. This file sits at the module root (`kai-avatar-animation`).
**One venv for the whole module, at the root: `venv\`** (recreated 2026-10-09 from the
pinned `requirements.txt`; the old `mirroring\venv` is obsolete and can be deleted).

```powershell
py -3.12 -m venv venv                                   # once, from the module root
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` includes `requirements-mirroring.txt`, `requirements-procedural.txt`
and `requirements-gui.txt` (each says why it needs what). A new package goes into the
right one of those, pinned. `cv2` comes from `opencv-contrib-python` only (mediapipe's
own dependency); never add `opencv-python` next to it.

**Always invoke the venv interpreter directly. Never rely on activation.** Venv
activation does not reliably persist between separate shell commands, and a command
that silently falls back to system Python will fail in confusing ways (MediaPipe and
scipy are only installed in the venv).

The procedural lane runs from the module root as modules:

```powershell
.\venv\Scripts\python.exe -m procedural_animation.procedural_conductor           # REPL
.\venv\Scripts\python.exe procedural_animation\tests\procedural_checks.py
```

The GUI and its checks run from the module root too (the GUI finds the `.task` model in
`mirroring\` by itself):

```powershell
.\venv\Scripts\python.exe gui.py
.\venv\Scripts\python.exe tests\gui_checks.py
```

The live lane runs **from `mirroring\`** (the `.task` models are looked up relative to the
working directory, and `conductor.py` is not edited without Malte's approval - approved
so far: the root translation, and on 2026-10-16 the Live Link subjects, the
`live_link\` imports and the `sending` flag for the GUI's mute, see Open items):

```powershell
..\venv\Scripts\python.exe conductor.py --debug --camera 1
..\venv\Scripts\python.exe tests\solver_checks.py
```

In the debug window: `c` calibrates, `Esc` quits.

The venv has **no torch and no GPU stack**, and must stay that way. Everything that
needs torch/CUDA runs on the Spark, in its own venv (`remote_kimodo_service\requirements.txt`).

### Repo layout

```
README.md, CLAUDE.md, TODO.md, *_FINDINGS/_Findings.md, requirements*.txt, venv\ (untracked)
gui.py                  the one GUI, both lanes (shared, so at the root)
gui_sequencer.py        the Prompt tab's Sequencer sub-tab (imported by gui.py only)
tests\                  gui_checks.py (the GUI's two lanes: side by side, mute, hold; the Sequencer)
live_link\              shared by both lanes: subjects.py (the Live Link subject names),
                        pose_osc.py (pose → OSC 9001), face.py (Live Link Face → UDP 11111)
mirroring\              live lane only; flat modules that import each other by name
  ├─ tests\             solver_checks.py, ue_head_probe.py
  ├─ recordings\        raw landmark captures (+ trims.json)
  └─ *.task             MediaPipe models (holistic_landmarker.task is untracked: download link
                        in mediapipe_holistic_capture.py)
procedural_animation\   retarget, BVH reader, source skeletons, the CLI; tests\ (+ fixtures\)
remote_kimodo_service\  Spark service + its requirements/venv; Windows client, cache (cache\,
                        untracked), contract, adapter, player, fake server
assets\kimodo\          soma_skeleton\ (the T-pose BVH the retarget is built from),
                        clips\kimodo-gen + clips\editor-gen (the 243 test clips)
docs\                   procedural-animation.md, remote-kimodo-streaming.md
tools\                  one-off Blender / Unreal import scripts (hard-coded paths of other machines)
_old\                   archived, never edited or imported - see _old\README.md
```

No live-lane module may move into a package: they import each other as top-level
modules, and moving one means editing `conductor.py` / `pose_solver.py` imports.
**Rule (Malte, 2026-10-16): each lane's folder holds only that lane's code; code both
lanes use sits at the module root** (`gui.py`, `tests\gui_checks.py`, `live_link\`).
How the folders find each other: `conductor.py` puts the module root on `sys.path`
(for `live_link`); `gui.py` and `procedural_animation\__init__.py` put `mirroring\` on
it (for `conductor`, `pose_solver`); `live_link\` imports nothing from either lane at
run time (`BoneTransform` is a type hint only).

## Architecture

### Live lane

```
webcam (cv2, MJPG, up to 4K)
  └─ conductor.py            owns the single shared camera + the detector,
     │                       smoothing, debug overlay, recording, all sockets
     ├─ mediapipe_holistic_capture.py   ONE inference pass → pose + face + hands
     │    ├─ PoseFrame  (33 world landmarks, with visibility/presence)
     │    ├─ FaceFrame  (52 ARKit blendshapes + 478 face mesh landmarks)
     │    └─ HandsFrame (21 landmarks × 2 hands)
     ├─ head_pose_capture.py            DISABLED — commented out, see below
     ├─ pose_solver.py        pure math: landmarks in, 60 BoneTransforms out
     │    │                   ALSO the single source of head orientation
     │    ├─ live_link\pose_osc.py  → OSC 9001 → MediaPipeLiveLink (UE5)
     │    └─ live_link\face.py      → UDP 11111 (Epic's Live Link Face)
     │                                          blendshapes + head yaw/pitch/roll
     └─ landmark_recorder.py            optional --record dump for offline checks
```

Solver inputs, all optional except the first; each missing input degrades one
part of the solve rather than failing:

```python
solve(pose_world_landmarks, face_landmarks, image_size, left_hand, right_hand)
solve_hands(pose_world_landmarks, left_hand, right_hand)
```

MediaPipe is used through the **Tasks API** (`mp.Image`, `.task` model bundles).
The legacy `mp.solutions` namespace and `mediapipe.framework.formats.landmark_pb2`
**do not exist** in the installed version. Drawing helpers come from
`mediapipe.tasks.python.vision`.

### Procedural lane

```
 Spark (kaspar / spark-001, user etlam)      Windows laptop                                Unreal
┌──────────────────────────┐  HTTP / NPZ   ┌───────────────────────────────────────┐  localhost ┌────────┐
│ kimodo_service.py        │ ◄───────────► │ procedural_conductor (REPL / one-shot)│  UDP 9001  │ Manny  │
│  warm model, Lock,       │  via SSH -L   │  → kimodo_client → clip_cache (disk)  │  ────────► │  → MH  │
│  /generate  /health      │  tunnel       │  → kimodo_adapter → Retargeter        │  UDP 11111 │        │
│  bound to 127.0.0.1:9000 │               │  → player (60 Hz) → existing encoders │  ────────► │        │
└──────────────────────────┘               └───────────────────────────────────────┘            └────────┘
```

Generated motion enters the pipeline **at the same seam as the solver's output**: a
`list[BoneTransform]` in the 60-bone order. Everything downstream (encoders, plugin,
Manny AnimBP, IK Retargeter, `ABP_Face`) is reused untouched.

**Status:**

- Phase 0 done: BVH reader, source-skeleton tables, retarget and player; saved BVH
  clips play into Unreal through the existing pipeline.
- Phase 1 working end to end (2026-10-07, `55a284d` "1st working remote kimodo
  connection drives MetaHuman"): `remote_kimodo_service/` holds the Spark service, its
  `requirements.txt`, the NPZ contract, the adapter, the client, the disk cache and the
  loop player; `procedural_animation/procedural_conductor.py` is the CLI
  (`procedural_conductor_bvh.py` is the frozen Phase 0 copy, BVH only, do not extend).
  Plain playback until 2026-12-14; then chaining (see below).
- GUI front end (2026-10-09, `ae35a1d`): the Prompt tab in `gui.py` drives the
  same pieces as the CLI (one generation thread, the cache, `LoopPlayer`) - see "gui.py".
  Run for real with the Spark and Unreal on 2026-10-13 (Prompt tab); both lanes at once
  with the camera (2026-10-16) is still to be run for real.
- Sequencer (2026-12-09, Malte): a timeline of prompts in the Prompt tab, generated in
  the background in timeline order and played in order on the same `LoopPlayer`, plain
  hard cuts until 2026-12-14. Offline only so far: checked with a fake Spark and as a
  window; not yet with the real Spark and Unreal.
- **Seamless chaining (2026-12-14, `docs\seamless-motion-queue.md`):** a clip continues the
  one before it - its last 8 frames are constraints on the next single-prompt Kimodo call
  (contract v2 `history`/`closing`, `kimodo_chaining.py` on the Spark; never `multi_prompt`).
  Ran on the Spark offline (`tools/chain_offline.py`, seams met to 0.000 cm). On Windows:
  the REPL runs on the timeline engine (`timeline.py`, `motion_scheduler.py`,
  `segment_generator.py`, `TimelinePlayer`); the Queue and the Sequencer stay on `LoopPlayer`,
  which now hands over seamlessly and can `splice`, and chain their requests. Offline
  only (mock / fake Spark); the run with the real Spark and Unreal is open (`TODO.md` §12).
- ARDY streaming, the mixer with the webcam lane, and ARDY-SOMA are later
  (`procedural-animation.md` §6).

## Procedural lane — invariants

Do not break these. Each one comes from a failure in the earlier MetaHuman-direct
attempts (`procedural-animation.md` §3) or from the network measurements.

1. **No edits to `pose_solver.py`, `conductor.py`, the plugin or any Unreal asset**
   to make generated motion work. Import their tables, `BoneTransform` and encoders
   read-only. If something seems to require an edit there, stop and ask.
2. **Never swizzle quaternion components.** No `[x, z, -y, w]` tricks, no
   conjugates. The change of basis is `C · R · Cᵀ`, never `C · Rᵀ · C`. Source
   skeleton space (RH, Y up, +Z forward, metres) → Manny component space
   (X = character's left, Y = forward, Z = up, cm).
3. **Retarget global rotations against Manny's measured rest pose**, then
   `local = parent_global⁻¹ · global` over the **full** Manny chain (including the
   unstreamed `spine_03`, `spine_05`, `neck_02`). Never copy local rotations across rigs.
4. **Mapping tables are per source skeleton, never shared by name.** In SOMA,
   `LeftLeg` is the thigh and `LeftShin` the calf. In ARDY-Core, `LeftUpLeg` is the
   thigh and `LeftLeg` the calf.
5. **The service returns raw source data and knows nothing about Manny.** The NPZ
   holds global rotations, root positions (metres), foot contacts, fps, bone order
   names, and prompt/seed metadata. All Manny knowledge stays on Windows, next to
   the tests that cover it.
6. **The network never sits on the real-time path.** The 60 Hz player never waits on
   a request, the disk or a retarget: clips reach it already retargeted, through a
   queue. While a request is in flight, the current clip keeps looping (v1; later the
   idle loop). Never a frozen pose. Unreal only ever receives packets from `127.0.0.1`.
7. **Windows always initiates connections.** No inbound firewall rules, works from
   any network.
8. **Cache every returned clip on disk**, keyed by prompt + seed + frame count +
   steps + model name (+ contract version). Only clips that passed validation are
   cached. If the Spark is unreachable, the cache is the library.
9. **Packet invariants:** the pose packet is always 421 floats; `present=1.0` while
   playing. The head for the MetaHuman goes through `head_rotation_to_curves()`
   unchanged, with `head_rotation = G_manny[head] · rest_global[head]⁻¹`.
10. **Services bind to `127.0.0.1` or the Tailscale IP, never `0.0.0.0`.**
11. **Kimodo `post_processing=True` stays on** (foot-skate cleanup, constraint
    enforcement).
12. **Units:** the Kimodo NPZ is in metres; the retarget skeleton (from the BVH) is in
    cm. The frames must be in the skeleton's units: the adapter multiplies by 100.
    (Setting `units_to_cm = 100` on the BVH skeleton does nothing: the root scale
    cancels a factor applied to rest and frames alike.) Kimodo's 77 joints are the BVH
    joints minus the `Root` wrapper, same order; Root gets an identity rotation, and
    the root position is the Hips joint's own (`posed_joints[:, Hips]`).
13. **The NPZ proves its own meaning.** It carries `posed_joints`; FK over the standard
    T-pose offsets with its rotations must reproduce them (0.5 cm), or the clip is
    refused and never cached. This is what catches a convention change, a transpose or
    a unit slip in a future Kimodo version. Native-convention rotations are recognised
    and converted, as for BVH files.

## Spark access

| | |
|---|---|
| Host | `spark-001`, Tailscale `100.83.6.8` |
| User | `etlam` |
| Node origin | Shared into Malte's tailnet from another account (`whatphilipcodes@`). That account's ACLs decide which ports are reachable. SSH is known to work |
| Location | Moved out of the Filmuniversität network (2026-10); stays out for the near future |
| Link | **Direct** since the move: `tailscale ping` 2026-10-07 `via 5.61.145.75:17793 in 35ms`, netcheck `MappingVariesByDestIP: false`. Before (university): relayed through DERP Frankfurt, ~45 ms with spikes, stall-then-burst on loss. Keep designing so a relay would still work |
| SSH auth | Password for Malte. Claude has a key, `~\.ssh\id_ed25519_spark` (installed 2026-10-07): `ssh -i ~/.ssh/id_ed25519_spark -o BatchMode=yes -o IdentitiesOnly=yes etlam@100.83.6.8`. **Read-only inspection only** - Malte installs packages and starts the service himself. Revoke by deleting the `claude-readonly@malte-laptop` line in `~/.ssh/authorized_keys` |
| Hostname | `kaspar` (Tailscale name still `spark-001`). Shared machine: user `philip` is also logged in, so the GPU may be busy with someone else's job |
| Hardware | NVIDIA GB10, driver 580.178.04, 121 GB unified memory (nvidia-smi shows no per-process VRAM), Ubuntu 24.04.5, aarch64 |
| Service port | `9000` (setting, not hard-coded); free as of 2026-10-07 |
| Python env | **Target: `remote_kimodo_service/venv`**, its own venv, recipe in `remote_kimodo_service/requirements.txt` (torch first, then the scenepic wheel, then `~/kimodo-src`, then the pinned file). **Not created yet** - Malte creates it. Until then: the old `~/project_kaspar/modules/kai-avatar-animation/pipeline-network-osc/venv` (Python 3.12.3, kimodo 1.0.0, torch 2.13.0 CUDA 13.0, transformers 5.1.0, fastapi 0.141.1, uvicorn 0.52.1, pydantic 2.13.4, numpy 2.5.1; read 2026-10-09). It is untracked, so it stayed at that path when the folder moved to `_old/`; the root `.gitignore` ignores it. (`~/ardy/ardy` is the ARDY venv, torch cu132; `~/ComfyUI/venv` unrelated) |
| Kimodo checkout | `~/kimodo-src` at `1aece8c` (2026-07-13), **locally patched** for aarch64 (MotionCorrection: `sse2neon.h`, `SIMD.h`, `CMakeLists.txt`); installed with `pip install --no-build-isolation ~/kimodo-src`. The plain git URL does not build here. Its dependency **scenepic** has no aarch64 wheel on PyPI and its sdist lacks the npm-built `dist/scenepic.min.js` (CMake fails): install `~/wheels/scenepic-1.1.2-cp312-cp312-linux_aarch64.whl` first (built 2026-08-04 from `~/scenepic` after `npm install && npm run build`) |
| Repo on the Spark | `~/project_kaspar/modules/kai-avatar-animation`. New code arrives by `git pull` (Malte); on 2026-10-09 it was at `9e47bd2`, behind `55a284d` and everything after. Start the service: `cd remote_kimodo_service && venv/bin/python kimodo_service.py` (until that venv exists: `../pipeline-network-osc/venv/bin/python kimodo_service.py`) |
| HF cache | `/opt/huggingface_cache` (also set system-wide in `/etc/profile.d/hf_cache.sh`); has `Kimodo-SOMA-RP-v1.1`, the LLM2Vec / Llama-3-8B text encoder, `ARDY-Core-RP-20FPS-Horizon40` |
| Kimodo API facts (read from the installed source) | `model.fps` exists (30). `global_rot_mats` and `posed_joints` come from one `somaskel77.fk` over the **standard T-pose** convention (`save_motion_bvh` converts to native only when `standard_tpose=False`), so the FK self-check holds by construction. `root_positions` = `posed_joints[:, root_idx]` (Hips). `foot_contacts` is bool (T, **6**) - measured on real output; the docs say 4. Post-processing replaces the locals before the 77-joint FK, so it stays consistent |

**Default transport: SSH port forward.**

```powershell
ssh -N -L 9000:127.0.0.1:9000 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 etlam@100.83.6.8
```

The Windows client talks to `http://127.0.0.1:9000`; the Spark service stays bound to
`127.0.0.1`. The base URL is a setting. If the direct check below passes, switching
to `http://100.83.6.8:9000` needs no code change. In use since 2026-10-07; after the
password it prints nothing (`-N`), which is the working state.

**Service lifetime: tied to the login session, on purpose.** Malte starts the service
by hand in his SSH session; it must end when he logs out. Do **not** use `tmux`,
`screen`, `nohup`, `disown` or a systemd unit, and do not add auto-restart. Because the
service can vanish at any time, the client must treat "connection refused / timeout"
as a normal state: print a clear message ("Spark service not reachable — start it and
the tunnel"), fall back to the cache, and never crash the player.

**Health and checks:**

```powershell
curl.exe -s http://127.0.0.1:9000/health          # through the tunnel
tailscale ping --c 5 100.83.6.8                    # "via DERP(fra)" = relayed
tailscale netcheck
# Direct-port check (only if you want to skip the tunnel). On the Spark:
#   python3 -m http.server 9000 --bind 100.83.6.8
curl.exe -s -o NUL -w "%{http_code} %{time_total}s\n" http://100.83.6.8:9000/
```

Re-run `netcheck` whenever the Spark or the laptop changes network. If `tailscale
ping` shows DERP again, forwarding UDP 41641 on the Spark's router usually restores a
direct connection. The direct-port check has not been run; the tunnel makes it
unnecessary.

## Kimodo service (runs on the Spark)

Built as `remote_kimodo_service/kimodo_service.py`, rewritten from
`_old/pipeline-network-osc/kimodo_service_handoff_osc_v3.py`. **Never edit the old Kimodo
services** (`_old/pipeline-network-osc/`, `_old/pipeline-network-editor/`, `_old/kimodo/`);
new Kimodo work goes into `remote_kimodo_service/`. Its `requirements.txt` is the recipe
for the service's own venv (`remote_kimodo_service/venv`, needs the patched
`~/kimodo-src`); keep it complete and pinned. The design rules it follows:

- **Keep:** FastAPI, model loaded once and kept warm, `asyncio.Lock` (a request is
  never interrupted mid-generation), shared HF cache, timing log.
- **Delete:** all OSC streaming and all quaternion swizzling.
- `POST /generate` — request JSON: `prompt`, `seed`, frame count / seconds, and since
  contract v2 (2026-12-14) optional `history` / `closing` motion windows (base64 NPZ; they
  replace the reserved `first_frame`): the clip continues the history and/or ends on the
  closing frames, built in `kimodo_chaining.py` from single-prompt calls with constraints,
  never `multi_prompt` (`docs\seamless-motion-queue.md`). Response: the clip as
  `np.savez_compressed` bytes, history overlap dropped, now with `smooth_root_pos`.
- `GET /health` — model name, loaded yes/no.
- **Synchronous request, 60 s client timeout** for v1. Add job-ID polling only if the
  relay proves to be a problem.
- Log generation time and transfer time **separately** per request (client side
  measures total, service side measures generation), so a slow day shows whether the
  GPU or the link is at fault.
- Kimodo limits to remember: max 10 s per prompt, 30 fps, ~17 GB VRAM mostly from the
  text encoder, hands are a static relaxed pose (not animated), no face.

## Procedural CLI (Windows)

`procedural_animation/procedural_conductor.py` is the one CLI entry point (don't add a
parallel one). The GUI's Prompt tab is the other front end; it reuses the CLI's pieces
(`Lane.fetch_detailed`, `parse_prompt`, `LoopPlayer`) rather than reimplementing them,
so anything that changes how a clip is fetched, validated or played changes in one place
for both. As built:

- `--prompt "..." [--seconds N] [--steps N] [--seed N|random]`: one-shot. Generate (or
  take from the cache), retarget, play once into Unreal, exit (`--loop` keeps looping).
  Exit code 3 if the Spark is unreachable and the clip is not cached, 2 on other errors.
- No source flag: the **seamless REPL** (2026-12-14): `MotionScheduler` + `TimelinePlayer`.
  A line appends a prompt that continues the motion; `/i <prompt>` interrupts a safe
  distance ahead of playback (latency estimate + `--margin-frames`); idle filler between
  prompts (`--no-idle`, `--idle-prompt`); `/clear /status /health /help /quit`.
  `--mock [LATENCY_S]` (no Spark), `--demo` (4 prompts + an interrupt, then the seam
  report), `--record FILE` (the played timeline as one NPZ, plays with `--clip`), `--history N`.
- `--plain`: the old REPL, unchanged. A typed prompt goes to a single **background generation
  thread** (one request in flight at a time, FIFO) while input stays responsive.
  Commands: `/list`, `/play N`, `/next`, `/status`, `/health`, `/help`, `/quit`.
- `--bvh <file>` (either Kimodo BVH convention) and `--clip <cached.npz>` work fully
  offline.
- Threads: main = REPL input; `generation` = cache → HTTP → validate → retarget → cache
  write → player queue; `LoopPlayer` = the 60 Hz send loop, nothing else.
- **Playback v1 (Malte, 2026-10-07): plain** (`--plain`, one-shot, library clips). Clips
  play exactly as retargeted. The current clip loops; a queued clip takes over when the
  current pass ends (since 2026-12-14 a slerped hand-over toward its frame 0: seamless
  for a chained clip; `/next` cuts at once). **No re-centring, heading alignment, crossfade, stage box or
  idle loop yet** - a new clip may start elsewhere, facing elsewhere. Get the base system
  proven first; those layers come later (crossfade ~0.3 s per-bone slerp, idle loop).
  One exception, approved 2026-10-09: the GUI's **"stay in place"** option (off by
  default) pins the pelvis X/Y to the clip's first frame, height kept, the same rule as
  Phase 0's `--root in-place`. Not in the CLI.
- Inline prompt options: `/s N` steps (**default 33**, `kimodo_contract.DEFAULT_STEPS`,
  shared with the Spark service; 100 until 2026-10-09), `/seed N|random` (default seed
  is fixed at 0, so a repeated prompt is a cache hit), `/t N` seconds (default 9, max 10).
- Cache: `remote_kimodo_service/cache/`, gitignored.
- Spark URL, timeout and cache directory are settings with defaults, not constants.
- `conductor.py` and the procedural script both send to 9001/11111, **each to its own
  Live Link subjects** (2026-10-16): `Kai_LiveTracking` / `Kai_ProceduralGen` (see
  "Live Link subjects per lane" under Open items). Two separate processes may run at the
  same time; Unreal picks or mixes the subjects (an AnimBP subject variable, Malte).
  Inside `gui.py` too (2026-10-16): both lanes run at once, each with Stop/Resume
  sending in the status report.
- Hooks added for the GUI (2026-10-09), additive, the CLI's behaviour unchanged:
  `Lane.fetch_detailed()` returns what `fetch()` only printed (timings, the NPZ's meta,
  the cache file); `fetch()` wraps it, so validate-before-cache exists once.
  `LoopPlayer.clear_pending()` takes queued clips back out, for the GUI's queue editing.

## MetaHuman setup in Unreal — what works, and the "sinking head" (2026-10-15)

Read before touching the MetaHuman actor or its AnimBPs. Everything here was read out
of the running editor via remote execution (nothing edited) and measured with
`tests/ue_head_probe.py --inspect`; full write-up in `mirroring\README.md` §6.

**The working setup** = `BP_NewMetaHumanCharacter`'s own component defaults:
`MannySource` on `SKM_Manny_Simple_LiveLink` (subject `Kai_LiveTracking`; was
`MediaPipePose` until 2026-10-16); `Body` on
**`MH_LiveLink_Retarget-Manny`** (`/Game/`, K.ai's own AnimBP: retarget via Epic's
`RTG_MH_IKRig`, plus the face - Live Link Pose `Kai_LiveTracking_Face` (was
`PythonConductor_Face`) → *Evaluate Pose
Asset* `PA_MetaHuman_ARKit_Mapping`; also references `CR_Distortion`); `Face` on
`ABP_Face` (copies the Body's pose and curves). Actor: **Use Live Link off, Use ARKit
off, subject None**, and view it in **Play (PIE)**. Verified by Malte 2026-10-15.

**Load-bearing facts:**

- **Never turn on the actor's "Use Live Link".** The construction script then swaps the
  Body (and with an empty subject the Face) to Epic's `ABP_MH_LiveLink`, which applies
  a subject's bones by name, *translations included* - meant for subjects that already
  are MetaHuman skeletons. With our Manny subject the MetaHuman gets Manny's bone
  lengths: `neck_01` 11.89 instead of 17.68 cm, clavicles 5.85 instead of 11.99 cm -
  the sinking head / "football gear" look, on both lanes. The subject field also feeds
  the Body only, so picking a face subject there breaks the body pose.
- **The editor viewport (not Play) only animates meshes with *Update Animation in
  Editor* on.** The construction script sets that flag from Use Live Link and resets
  it on every re-run (a tick in Details re-runs it - "updates once"). The Blueprint
  preview and Play always animate, which is why they always looked right. Workaround:
  `set_update_animation_in_editor(True)` from Python on `MannySource`, `Body`, `Face`,
  `SkeletalMesh` (holds until the next re-run). Permanent fix open (`TODO.md` §9).
- `ABP_Face` has no Live Link of its own; only `ABP_MH_LiveLink` and our
  `MH_LiveLink_Retarget-Manny` reference the ARKit mapping. Do not edit
  `ABP_MH_LiveLink` (Epic's shared asset, used by every MetaHuman).
- **Measure positions, not only rotations.** The earlier `--measure` read rotations
  only, so a head that turned correctly but sat 6 cm too low passed. `--inspect`
  compares bone lengths with the mesh's own reference (ratio 1.000 on the working
  setup).
- **Re-verify on this route** (`TODO.md` §9): the head-curve measurements below
  (absolute, 50°/unit) and the neck-seam / collar-fold observations were all made with
  Use Live Link on.

## Head rotation — who owns it, and why it is routed this way

Resolved and verified end to end in UE 5.8 (turned and leaning torsos with turned
heads land on target to 0.000°) - measured before 2026-10-15 with the actor on Use Live
Link, so rotations only; re-verify on the working setup above. Read before touching
anything head-related in Python or in Unreal.

### The Unreal finding

On a MetaHuman the **visible head is the Face skeletal mesh component, not the Body**.
`ABP_Face` has three graphs; the first one decides everything:

```
Body & Face:   Copy Pose From Mesh (Body)  → Base Pose  ┐
               Input Pose (Face's own anim)→ Blend Pose ├→ Layered blend per bone → InputPose
                                             weight 1.0 ┘
Head Movement IK:  Control Rig, gated behind `HeadControlSwitch > 0.5`
                   AND `Enable Head Movement IK`. MetaHuman Animator only —
                   a passthrough for us. NOTE: if Live Link Face ever delivers a
                   curve named HeadControlSwitch, this engages and becomes a second
                   writer to the head.
RigLogic:      facial solve. Does not touch head rotation.
```

The layered blend wins for every bone in its Layer Setup. With `head` inside that
filter, the Body's head rotation is **discarded** and replaced by whatever the Face
component's own animation carries: ARKit head rotation when Live Link Face is
connected, bind pose (identity) when it is not.

### The decision

**Send head rotation through the Live Link Face channel**, which the MetaHuman already
routes to the head, rather than rewiring Epic's asset.

1. **Distribution.** K.ai users only edit the Body AnimBP (our
   `MH_LiveLink_Retarget-Manny`: the retarget + the face Live Link nodes). No Epic
   MetaHuman asset gets edited, so nothing breaks when Epic restructures MetaHumans.
2. It repairs the Live Link Face head channel, which was independently broken.
3. Both head signals derive from the same basis, so they cannot disagree.

The body stream **keeps** its own head rotation (Manny-only and non-MetaHuman targets
depend on it). This applies to **both lanes**: generated motion also drives the
MetaHuman head via the face channel.

Measured behaviour of the curves on a MetaHuman (UE 5.8, `tests/ue_head_probe.py
--measure`): they set `neck_02` + `head` to an **absolute** component-space rotation,
50° per unit on every axis; `headYaw` + turns left, `headPitch` + looks up, `headRoll`
+ tips the head to the character's right; composed pitch · roll · yaw.

### The alternative, documented but not taken

Change the `Layered blend per bone` Layer Setup branch root from `head` to
`FACIAL_C_FacialRoot`. Works, but it is a per-user edit to an Epic asset. Keep as a
README note for users who want body-driven head.

## head_pose_capture.py — disabled, kept on purpose

**Comment the module out; do not delete it.** It is the seed of the face-crop
experiment under Open items.

- Measured: that standalone `FaceLandmarker` **never detected the face at performance
  distance** (31 of 652 frames, vs 597 for Holistic). Live Link Face's head
  yaw/pitch/roll was pinned at zero for the whole project until the solver-derived
  head replaced it.
- It cost a full extra inference pass per frame.
- Why it might come back: `FaceLandmarker` supports
  `output_facial_transformation_matrixes`; `HolisticLandmarker` does not. Running this
  module on a crop around the pose-derived head recovers that fitted matrix.

Leave the imports, the class and the call sites commented with a pointer to this
section.

## pose_solver.py — treat with care

This file took a long, painful debugging pass to get right. Do not refactor it
opportunistically.

**Core technique.** For each bone, compute the minimal **swing** rotation taking the
bone's rest direction to the direction measured from the performer, then convert to
parent-local with `local = parent_global⁻¹ * global`. Everything happens in Unreal's
component space (X = performer's left, Y = forward, Z = up).

Where a full orientation is observable, a basis is used instead of a swing, because
a swing leaves roll about the bone axis free:

| Part | How it is oriented |
|---|---|
| Torso, spine | Body frame from hips + shoulders |
| Arms, legs | Swing from rest direction to measured direction |
| `neck_01` / `head` | Full basis from the face mesh, split 40/60 (`NECK_SHARE`) |
| `hand_l` / `hand_r` | Full basis from the palm plane |
| Fingers | Swing, in the **hand's** frame (not the torso's) |
| `lowerarm_*` | Swing + half the wrist's twist (`FOREARM_TWIST_SHARE`) |
| Pelvis height | Derived so the lower foot sits on the floor (`ground_lock`) |

**Things that were tried and are WRONG — do not reintroduce:**

- Computing a delta against a hand-written T-pose reference table and composing it as
  `BIND_POSE * delta`. Not frame-correct: the delta lives in landmark space while
  `BIND_POSE` is a parent-local rotation in component space.
- Any "handedness conversion" such as `{-x,-y,-z,w}`. That is the quaternion conjugate,
  i.e. the inverse rotation. Landmark space is component space rotated 90° about Z —
  same handedness — so quaternions carry over directly.
- Hand-deriving `BIND_POSES` / `BIND_POSITIONS` / `FINGER_CHAIN`. They are verified
  against a `RefSkeleton` dump of `SKM_Manny_Simple`. If the mesh changes, re-dump.
- Welding `neck_01`/`head` into `TORSO_BONES`. That is what killed head rotation.
- Putting `neck_02` in `INTERNAL_BONES`. Unreal holds it at bind **relative to
  `neck_01`**, so once `neck_01` moves independently, `neck_02` must follow it by FK.
- Aiming the thumb `WRIST→CMC`. Manny's `thumb_01` **is** the thumb metacarpal, so it
  runs `CMC→MCP`. The old mapping sheared the whole thumb by 18–32°.
- Measuring the wrist's twist against the forearm directly. `hand_l`'s bind local
  contains a −67.8° roll, which then counts as twist and tips the arm by 34°. Measure
  against where the forearm *would* carry the hand at bind.
- Measuring torso lean against **vertical**. Manny's own hip→shoulder line is 5.8° off
  vertical. Lean is measured relative to the rig's rest torso.

**Non-obvious invariants:**

- `spine_03`, `spine_05` and `neck_02` exist in Manny but are NOT streamed. They are
  modelled internally anyway (`FULL_CHAIN`), because Unreal applies each streamed local
  transform relative to the bone's REAL parent. Omitting `spine_03` alone rotates the
  whole upper body by ~11°.
- `_convert_landmarks_to_ue_space` mirrors X (`Right = -lm.x`). MediaPipe reports the
  performer's LEFT side with positive `lm.x`.
- Twist about each **arm** bone's axis is unobservable from joint positions alone. The
  wrist is the exception, since the palm plane is measured.
- Metacarpals carry a few degrees of disclosed error: MediaPipe has no landmark at a
  metacarpal's base, so they are aimed `WRIST→MCP`. Every phalanx solves exactly.
- MediaPipe never reports "I can't see that limb"; it invents a landmark and lowers
  `visibility`/`presence`. Hence the occlusion gating.
- The face mesh is image-normalised only. Scaling x and z by width and y by height
  makes it metrically consistent.

### Head rotation for the face channel

The face channel re-expresses the **same** head orientation the solver already
computes (`PoseSolver.head_rotation` → `head_rotation_to_curves()`); there is no
second solve. The conversion is not a passthrough: the solver's head is relative to
the rig's rest torso, the curves are absolute in component space, so the torso
orientation is composed back in. The calibration's neutral head pose is the shared
zero reference for both lanes.

## Acceptance tests

### Live lane

```powershell
..\venv\Scripts\python.exe tests\solver_checks.py            # all recordings\*.npz
..\venv\Scripts\python.exe tests\solver_checks.py some.npz   # one capture
```

No camera needed. Asserted checks exit with code 1 on failure; real-capture checks
are reports. Any solver change must keep all asserted checks passing.

1. **Rest-pose identity** — the rig's bind pose in, bind pose out: 22/22 body bones,
   30/30 phalanx and thumb bones, metacarpals within their disclosed 12.5°. Plus:
   straight-ahead face mesh is a no-op; a turned head round-trips at 0.0000° after
   Unreal-style FK; wrist roll of ±45/−60° round-trips exactly.
1b. **Anatomical report** — rest pose with landmarks at the rig's REAL joint positions.
2. **Bind-pose FK** — upright, symmetric, `foot_l` at `(14.09, -0.99, 8.24)`.
2b. **Timed calibration** on a synthetic clock.
2c. **Occlusion gating** — follows confident landmarks, holds low-confidence ones
    without showing the invented pose, resumes monotonically, respects hysteresis.
2d. **Ground locking** — bind pelvis height preserved, foot stays on the floor through
    a crouch, `ground_lock=False` still ignores it.
2e. **Face-channel head round-trip** — synthetic head pose through the solver and out
    through `live_link\face.py`, recovered to the same yaw/pitch/roll, including
    frames with a **turned torso**.
2f. **Not-zero regression** — the face channel's head values vary on a recording with
    head motion.
3. **Absolute direction error on real captures** — per-bone 3D direction vs the
   performer, in absolute terms, NOT as an angle-from-spine.

**Ground truth is deliberately independent of the solver's own aim tables.** Checking
a bone against the same landmark pair the solver aims it by passes by construction and
hides a mis-mapped bone. Keep `BODY_TRUTH` / `FINGER_TRUTH` / `HAND_JOINT_AT`
anatomical.

### Procedural lane

Offline, no GPU, no engine, no Spark. Same philosophy: ground truth independent of the
retarget's own tables. The file is `procedural_animation\tests\procedural_checks.py`;
extend it rather than starting a new one. Its own numbering differs slightly: its 5 is
the wire format, 5b the player; 6 and 7 match the list below. Item 5's crossfade
continuity and stage box wait for those features (deferred, see Procedural CLI).

1. **Rest identity** — source rest pose in → Manny bind out, 22/22 body bones.
2. **Direction truth on real clips** — Manny FK bone direction vs the source's own FK
   direction for the anatomically matching joint pair, in absolute terms, on the
   existing library clips (`assets\kimodo\clips\*\*.bvh`).
3. **Change-of-basis sanity** — a source walking forward (+Z) moves Manny along +Y;
   raising the source's left arm raises `upperarm_l`. Catches transpose/inverse and
   left/right swaps.
4. **Head channel** — `head_rotation_to_curves()` round-trips to the retargeted head on
   a clip with the torso turned.
5. **Player** — fixed 421-float packets, slerp continuity at clip boundaries (no
   per-bone jump above a threshold between consecutive sent frames), re-centring keeps
   the pelvis inside the stage box.
6. **Client resilience (new, needs no Spark)** — against a stub server or a closed
   port: timeout, connection refused and a malformed NPZ each leave the player running
   and fall back to the cache with a clear message. A cache hit never touches the
   network.
7. **NPZ contract** — a fixture NPZ with the documented keys, shapes and units (metres,
   `fps`, `bone_order_names`) loads through the client into the retargeter. Covered
   twice: BVH-derived NPZs must retarget identically to the BVH path, and the REAL
   Kimodo clip `tests\fixtures\kimodo_real_turn_around_2s.npz` must pass the FK
   self-check and the bone-direction truth (float32 tolerance 0.01°, measured 0.0003°).

Current state (2026-12-14): 85 checks, all pass, over all 243 BVH clips plus the real
fixture, including the two GUI hooks (`clear_pending` in 5b, `fetch_detailed` in 6),
check 8, chaining (contract v2 keys and windows, `generate_segment` on a stub model, seam
metrics), and check 9, the seamless queue on Windows (timeline, mock generator, scheduler
append/interrupt/late arrival/idle/failure, `TimelinePlayer` across seams, starved and muted,
threads end to end, a chained clip through the fake server cached), and 9b, `LoopPlayer`'s
seamless hand-over (fails on the old hold-then-jump) and `splice`.

### GUI: both lanes

```powershell
.\venv\Scripts\python.exe tests\gui_checks.py      # from the module root
```

Offline, no camera, no Unreal, no Spark, no window: the real `Conductor` send path (a
fake camera), the real `ProceduralLane`, `LoopPlayer` and `GenerationWorker`, against
stand-ins and real UDP sockets that record every packet. Exit code 1 on failure. It
guards what nothing else would notice breaking - both lanes sending side by side, and
the mute that holds the last frame:

1. **Side by side:** the webcam lane and the player send in the same 0.2 s; stopping
   one leaves the other sending; the player's last packet is present=0.
2. **Webcam mute** (real Conductor, real UDP): `Kai_LiveTracking` / `_Face` while
   sending; Stop sending → exactly one present=0 with the last pose sent, then silence,
   the face included; Resume → present=1; camera stop → one present=0 unless already
   holding, pose socket closed.
3. **Procedural mute:** one present=0 with the last pose sent, then silence while the
   clip plays on (same clip, same clock); Resume → present=1; a restarted player
   inherits the mute; Stop playback while muted sends nothing more.
4. **In flight:** a generation running across Stop playback lands in the cache, is
   never played; the request queued behind it is never sent; later it is a cache hit.
5. **Queue editing and player restart** (remove/reorder via `clear_pending`; a restart
   carries the current and queued clips in order; Stop starts a new session).
6. **Generation-time text, stay in place.**
7. **Sequencer** (`gui_sequencer.SequencerLane`, real player, fake Spark): Send generates
   nothing; Play plays the first block and generates the rest in timeline order;
   auto-continue + loop sequence; a reorder while playing; manual mode loops until
   Continue, which cuts at once; a next block not ready - the current one loops, no gap
   in the packets; a failed block is skipped; the end of a non-looping sequence holds
   once; nothing is requested outside a session; the Queue taking over; JSON round trip
   and refusals; a block's ID equals its cached (chained) clip's; Continue at the end of the
   pass.
8. **The Queue, seamless:** a prompt continues the clip before it; one whose predecessor is
   generated again waits for it; re-chained while in flight → generated again; Interrupt
   splices ahead of playback and hands the queued clip back. **8b**, the Sequencer's loops:
   the last block closes on block 1, which resumes from frame N; auto-continue off: every
   block starts and ends on block 1's home window and loops onto itself without a jump.

Current state (2026-12-14): 59 checks, all pass. Checks 1-3 were verified to fail
when the held frame or the face mute is broken; the Continue check failed on the first
version of the Sequencer (the next tick took the block back before the player saw it).

Then the Unreal check, stage by stage like `tests/ue_head_probe.py`: stream a handful
of known poses and read the MetaHuman bones back - rotations (`--measure`) **and**
positions (`--inspect`, bone lengths vs the mesh's reference; see "MetaHuman setup").

### Current numbers (live lane, rest.npz / motion.npz)

| Metric | Baseline | Now |
|---|---|---|
| Body bone directions | 0.07° / 0.18° | 0.00° / 0.00° (trusted frames) |
| All finger bones | 11.2° / 10.9° | 0.00° / 0.00° |
| Palm orientation | 19–26° / 25–47° | 3.0–3.8° / 3.1–4.1° |
| Head turn | dead (welded to chest) | exact; −30…+35° yaw, −19…+43° pitch |
| Lowest foot point | −2.0…+39.6 cm | 0.75 cm, every frame |
| Legs held (occluded) | n/a | 17–22% of frames |

The `hand_l`/`hand_r` rows read 10–25° because they are measured against the *pose*
model's INDEX point, which disagrees with the dedicated hand model by 15–23° RMS.
Not solver error.

### Recording new captures

```powershell
..\venv\Scripts\python.exe conductor.py --debug --camera 1 --record recordings\name.npz
```

Raw landmarks (pre-solve, pre-smoothing), so recordings stay useful across solver
rewrites. Add a trim window to `recordings\trims.json`; the walk to and from the
laptop is in every clip and is not performance.

## Calibration

`c` in the debug window, or the GUI button: a 3 s countdown, then the torso lean and
the neutral head pose averaged over 30 frames. Single frames of the same standing clip
spread 5.4–7.5°, so one snapshot is not enough. State machine:
`PoseSolver.begin_calibration()` / `update_calibration()`; `conductor` drives it per
frame, the GUI polls the result on the main thread.

MediaPipe's forward-lean bias is **not constant across setups** (~18° in early
sessions, ~7° recently). Always calibrate; never hardcode. Calibrate square to the
camera (a turned torso under-counts the lean; open item).

## gui.py — Tkinter control surface for both lanes

A wrapper; it reimplements no tracking, solving, retargeting or network logic. Two
tabs, one per lane - **views only** (2026-10-16, Malte): showing a tab starts or stops
nothing. Both lanes run and send at the same time, each to its own Live Link subjects
(`Kai_LiveTracking`, `Kai_ProceduralGen`); Unreal picks or mixes them.

**Tracking tab** - drives a `Conductor` (one GUI hook: its `sending` flag).
`python conductor.py --debug --camera 1` must keep behaving identically. It monkeypatches
`cv2.imshow`/`waitKey`/`namedWindow` before constructing `Conductor`, runs `run()` on a
daemon thread. Frame queue is `maxsize=1`, drop-when-full: **the GUI must never apply
backpressure to the capture loop.** Live controls (no restart): smoothing alphas, torso
lean, calibrate, overlay/FPS toggles. Restart-required: camera index/resolution, model
paths, ports/IPs, confidence thresholds - these mark the panel dirty and enable
**Apply & Restart**. The window height follows the camera aspect on this tab.

**Prompt tab** - a front end to the procedural CLI's pieces: prompt entry (inline
`/s /t /seed` work), a highlighted now-playing card (pass, progress), the queue in play
order (▲▼ / Remove / Clear only reorder or drop clips; Next; Stop playback), session
history (Replay), the cache as a Library, Play file… (BVH/NPZ), a Spark indicator
(`/health` every 5 s while the tab shows), and every CLI option. Defaults equal the
CLI's, except loop (on, as in the REPL). Live: loop; speed from the next clip start;
stay in place for clips finishing after the change. Advanced + **Apply**: Spark URL,
timeout, cache dir, model, send rate, head channel, dry run (a player restart carries
the current and queued clips). Targets are shared with Tracking › Advanced. Since
2026-12-09 all of this is the **Queue** sub-tab; the **Sequencer** sub-tab sits next to it.

**Sequencer sub-tab** (`gui_sequencer.py`, decided by Malte 2026-12-09) - a timeline of
prompts on the same player, cache, `Lane` and Spark settings as the Queue:

- **Timeline:** one track, left to right, horizontal scroll; blocks packed end to end
  (no gaps), width = length (max 10 s), titled by the prompt, with an ID `#xxxxxx` = the
  first 6 hex of the cache key of the block's **chained** request (since 2026-12-14: the
  same prompt behind another block is another motion, so another ID; `#······` until the
  block it follows is generated; it is also the end of the cache file's name). Drag to reorder; Delete removes;
  double-click edits (a changed block is generated again); right-click: play from here,
  edit, retry, delete.
- **Transport:** Play, Continue (at the end of the current pass, the seamless point), Stop.
  *Auto-continue* (on: the next block at the end of the current pass; off: the current block
  loops until Continue). *Loop
  sequence* (on: first after last; off: the last block plays once, then one present=0).
  Save / Load JSON (`"format": "kai-sequence"`, version 1: the blocks' requests and these
  settings, no motion data; default folder `assets\kimodo\sequences\`).
- **New block:** prompt + duration; Send appends a block and **generates nothing**.
  Advanced (collapsed): steps, seed (+ random, drawn at Send so a saved sequence repeats
  exactly), stay in place (from the next block on).
- **Generated motion:** every cache clip as a tile with its ID from the file name, ↪ for a
  chained clip (newest first, filter); drag one into the timeline, double-click appends -
  its prompt is generated for its new place (a cache hit at position 1 or behind the block
  it was made after).
- **Seamless (2026-12-14):** auto-continue on: block 1 plain, each next block continues
  the one before; with loop sequence the last block also ends on block 1's first N frames
  and block 1 plays from frame N after the wrap. Auto-continue off (or one looping block):
  block 1 is generated plainly once as the "home"; every block starts and ends on its
  first N frames, so each loops onto itself and Continue is seamless. A block is ready only
  if made for its current place (`_targets`), so a move, edit, delete or mode change
  regenerates what follows, in order; the block on air is never replaced.
- **Generation:** only while a sequence runs (Play .. Stop/end). Play generates the first
  block and plays it; one thread (`sequencer-generation`) generates the rest in timeline
  order from the block on air, then the ones before it, one request at a time. A
  generated block keeps its motion, so a second Play needs no Spark. A failed block is
  skipped (Retry, or the next Play retries it).
- **Never a frozen pose:** if the next block is not ready, the one on air loops until it
  is. `SequencerLane` keeps at most one clip in the player's queue (via
  `ProceduralLane.rearrange`) and learns what is on air from the player's `on_start`
  event, never by assumption.
- **One player, the last one used wins:** Play here = Stop playback for the Queue (player
  restart, new epoch); a clip queued in the Queue ends the sequence (`release()`), its
  block on air loops until that clip takes over; Stop playback in the Queue stops the
  sequence too.
- `gui_sequencer.py` never imports `gui.py` (that runs as `__main__` and would load
  twice): `ProceduralLane`, `held_in_place`, the palette and `CollapsibleSection` are
  handed in.

**Generation time** per clip: fresh = Spark GPU time + link (+ queue), from the
response; cached = the ORIGINAL GPU time and date, which the Spark already writes into
every NPZ's `meta_json` (`generation_s`, `created`) - no cache change was needed.

**The status report** (bottom of the window, both tabs): one row per lane - what it
sends, to where - and a **Stop sending / Resume sending** button. Decided by Malte
2026-10-16:

- **Mute, not stop:** the lane keeps running (camera + solve, or the player: time and
  the queue run on); only its packets stop. Starting and stopping a lane stays with
  Start/Stop (Tracking) and Stop playback (Prompt).
- **Held last frame:** the frame / tick the mute takes effect, the lane's last pose
  sent goes out once more with **present=0**, from the lane's own thread (so no
  present=1 can overtake it), then nothing until Resume. The face channel just stops:
  Unreal keeps the last expression. Stopping a lane leaves the same held frame (camera
  Stop: `send_tracking_hold`; the player: `LoopPlayer.hold_last` on stop and after the
  last clip with loop off) - once, never twice.
- The mute survives restarts: `PipelineController.sending` and `ProceduralLane.sending`
  are applied to every new Conductor / player.

**`ProceduralLane`** (Tk-free, covered by `tests\gui_checks.py`) replaced the old
`LaneController`: the player runs from window start to close; `restart_player`
replaces it for new send settings (carrying the current and queued clips) or for Stop
playback (an epoch number per playback session: a generation in flight across a Stop
finishes into the cache and is not played; ready clips become "not played", waiting
requests are cancelled unsent).

Reads private attributes, read-only, each commented: the OSC client's `_sock` (to close
it), `LoopPlayer._thread` (did a stop really end it).

**Threads:** Tk main thread only touches widgets; conductor, 60 Hz player, one
generation worker, the health poller, and a short-lived thread for every stop and
restart (anything that joins) report through one event queue drained via `root.after`.
Errors are one line in the tab, never a traceback.

## Lessons from Dollars MONO (reverse-engineered 2026-10-11)

Source: `REA_FINDINGS.md` (module root). Read its CONSOLIDATED SUMMARY and S1-S9; where
its chronological log disagrees with them, the summary wins. Nothing was copied: the
notes describe algorithms in our own words. Labels there: confirmed (code, scene data or
packets) vs inferred. **None of this is implemented.** Each item below is a proposal
for Malte to approve first ("Architecture first"), and any `pose_solver.py` change must
keep `solver_checks.py` passing and be measured against the recordings before and after.

What it is: a Unity app using MediaPipe-family landmarks (plus an encrypted network of its own),
solving onto a humanoid avatar with **the same 52-bone Manny list and bind rotations as
ours**, sending JSON over UDP at **~20 Hz**. So its differences come from the solver,
not from a better rig or detector. The encrypted model files were deliberately not opened.

Confirmed numbers worth reusing:

| Topic | Dollars | Ours now |
|---|---|---|
| Landmark filter | One Euro per coordinate, minCutoff 0.25 Hz, beta 4.5/9/18/38/55 (sensitivity 1-5), dCutoff 30 | EMA on bones (`PoseSmoother`), no landmark filter |
| Rotation smoothing | `SmoothDamp` per quaternion component, 0.05 s, renormalised | EMA/NLERP alpha |
| Leg gate | left/right segment-length ratio (shorter/longer): hold < 0.6, trust again ≥ 0.8 for 2 updates; plus a frame-to-frame jump test (0.55/0.65 × leg length) | visibility/presence < 0.5 hold, > 0.65 resume |
| Leg recovery | whole chain (thigh+calf+foot) together, **smoothstep** `(3-2t)t²` over 6 pose updates (~0.3 s) | per bone, linear over `HOLD_BLEND_FRAMES` = 8 render frames |
| Other regions | continuous weight `clamp((vis-0.4)/0.3, 0, 1)` per landmark pair (nose, wrists, hips 23/24, ankles 27/28); blend **toward a base/idle pose**, not a freeze; `t = max(angleWeight, visWeight)`, `angleWeight = clamp(largest Euler angle / 20°, 0, 1)`; 0.25 s hold then 0.25 s fade | hard hold-and-freeze |
| Spine | not rigid: bend splits ~0.26 / 0.61 / 0.13 over spine_01/02/04, pelvis carries extra lean (packets; mechanism unknown) | one rigid `body_rot` for pelvis + spine |
| Neck/head | neck takes ~0.38 of **pitch** (0.29-0.49), ~0 of **yaw** (≤ 2.7° while the head turns -73..+56°); neck counter-rotates the spine (corr -0.955), keeping the head level | `NECK_SHARE` 0.4 on all three axes |
| Root translation | pelvis position only (cm), Y = real camera distance; `delta = (hip - initial) × hipWeight`, SmoothDamp 0.03 s / max speed 15, optional snap; hips lost → **glides back to rest**, never freezes; off in upper-body mode | PnP root (v1, 2026-10-15): X/Y from origin, step limit 20 cm/frame, hips lost → **frozen** (glide TODO), gain + FOV settings |
| Camera level | one-shot pitch estimate from the body axis, then **all** landmarks rotated by it | `torso_lean_offset_deg`, torso only |

What this answers for our open items:

- **Root translation: built** (2026-10-15) with PnP instead of their unknown depth
  source - see Open items. Still to take from Dollars: the hip-visibility gain and the
  glide to rest on loss (S5/S9). The plugin applies the pelvis position (confirmed).
- **Wobbly head:** strongest candidate is the missing landmark filter. Try a One Euro on
  the face-mesh points that build the head basis (offline on recordings, measure jitter
  and lag before/after), before touching `NECK_SHARE`.
- **Ear/nose fallback head:** their pattern fits it: weight by nose visibility,
  overridden by the 20° angle weight so a clearly turned/bent head is still followed.
  Head *target* source in Dollars is unknown, so this does not decide face-mesh vs ears.
- **Spine lean / head sinking:** S1-S3 (curved spine, pitch-only neck share, neck
  counter-rotation). Would change asserted solver checks only if bind/rest change; they
  should not.
- **Procedural lane, deferred playback layers:** their recovery (smoothstep over ~0.3 s,
  whole chain, shortest-path slerp) is a field-proven shape for our planned ~0.3 s
  per-bone crossfade; use smoothstep, not linear. Their "blend toward a base animation,
  root glides to rest" is the same idea as our idle loop.
- **present=0 hold (GUI):** Dollars sends `present=0` only during warm-up, never
  during movement; on loss it blends to a base pose instead. Useful context for what
  a held present=0 frame should do in Unreal, not an answer to what our plugin does.
- Still unknown there too: knees converging (not studied), what `enhanced`/`multi` do.

## Open items

### Next up

- **Live Link subjects per lane (decided and built 2026-10-16, Malte; Unreal check
  open).** Both lanes send on the same ports, each to its own subjects; Unreal chooses
  or mixes them (AnimBP subject variable, or two *Live Link Pose* nodes → *Layered blend
  per bone*, which could take over the Phase 3 mixer). The names live in
  `live_link\subjects.py` (the plugin repeats the two pose names to pre-register them);
  both encoders take the subject as a required
  argument (no default, so a sender cannot land on another lane's subject):

  | Lane | Pose OSC address (UDP 9001) | Pose subject | Face subject (UDP 11111) |
  |---|---|---|---|
  | Live (webcam) | `/kai/pose/Kai_LiveTracking` | `Kai_LiveTracking` | `Kai_LiveTracking_Face` |
  | Procedural (Kimodo) | `/kai/pose/Kai_ProceduralGen` | `Kai_ProceduralGen` | `Kai_ProceduralGen_Face` |

  Plugin (`MediaPipeLiveLinkSource.cpp`): accepts only `/kai/pose/<Subject>` (no `/` in
  the name), one source for all; binds to all interfaces but drops every packet whose
  sender is not loopback (binding to `127.0.0.1` does not work: Epic's OSC receiver swaps
  a loopback bind address for the LAN IP, which then never sees 127.0.0.1 traffic). The
  module adds that source itself at engine start (Live Link keeps no sources between
  sessions) and the source registers `Kai_LiveTracking` / `Kai_ProceduralGen` at once, so
  they are pickable before any packet; other `/kai/pose/<Name>` subjects appear on their
  first packet. **Build the editor in Development** - a DebugGame-only build (2026-10-16)
  left the editor on the old DLL, and no body subject appeared. The face needs no
  plugin change: Epic's Live
  Link Face source makes one subject per name in the packet. **`/mediapipe/pose`,
  `MediaPipePose` and `PythonConductor_Face` are removed completely** - no fallback, no
  alias (Malte: no orphan code); `mediapipe_pose_osc_protocol.py` and the dead code in
  `conductor.py` that used it went to `_old\`. Malte re-points the Blueprints: Manny's
  Live Link Pose → `Kai_LiveTracking`, `MH_LiveLink_Retarget-Manny`'s face node →
  `Kai_LiveTracking_Face`. Tests: procedural 5 and GUI 4 assert the literal names.
  **Step 2 built 2026-10-16:** both lanes at once inside the GUI too - tabs are views,
  a status report mutes each lane (see "gui.py"); a stopped or muted lane's subject
  holds its last frame with present=0 (Malte).
  **Unreal blend, working 2026-10-16 (Malte):** two *Live Link Pose* nodes (one per
  subject) into a *Blend*, Alpha = a `PoseBlend` float (Instance Editable) on the
  character. The MetaHuman retargets from its **own** `MannySource` component
  (*Retarget Pose From Mesh*, Parent Skeletal Mesh Component), not from the ThirdPerson
  Manny, so `PoseBlend` must live on `BP_NewMetaHumanCharacter` too. That Blueprint is
  an **Actor, not a Pawn**: *Try Get Pawn Owner* returns None there and offers no cast to
  it - read it with *Get Owning Actor* → *Cast To BP_NewMetaHumanCharacter* (the shared
  Manny AnimBP chains this after the cast to `BP_ThirdPersonCharacter`). The head comes
  from the face subject, so `MH_LiveLink_Retarget-Manny` blends the two `_Face`
  subjects with the same `PoseBlend`. A subject pin bound to a variable switches at
  runtime; compiling an AnimBP during Play only took effect after restarting Play.

- **Kimodo on-demand lane (Phase 1): working, now tune by eye.** Drives the MetaHuman
  end to end (2026-10-07). Real output: standard convention, FK self-check 0.00003 cm,
  `root_positions` = Hips exactly, 40 Manny bones within 0.0006° of Kimodo's own joints.
  Measured on the GB10, 270 frames (9 s): 100 steps 5.8 s warm (7.3 s first request),
  50 steps 2.9 s, 25 steps 1.5 s, 10 steps 0.7 s; transfer of the ~890 KB NPZ 0.3-1.3 s
  (direct link, through the SSH tunnel); `/health` round trip 76 ms. Default steps set
  to 33 (Malte, 2026-10-09): 2.0-2.1 s on the GB10, link 0.8-1.6 s (2026-10-13, read
  from the GUI).
  Next: the deferred playback layers.
- **GUI with both lanes: check it for real.** The Prompt tab ran with the real Spark
  and Unreal on 2026-10-13 (fresh and cached clips, queue, library, loop, stay in place).
  Both lanes at once (2026-10-16) has run offline and as a window without a camera
  only. Check in Unreal: camera and a clip at the same time, switching the AnimBP's
  subject; Stop/Resume sending on each lane; what Manny/the MetaHuman do on a held
  present=0 frame (the plugin's `present` handling is not visible from here).
- **Head yaw beyond 75° on the face channel (open problem, procedural lane).** The Live
  Link Face head curves are ABSOLUTE component-space rotation, measured in Unreal as
  linear only up to 75°. Generated motion turns the whole body: measured over 243
  existing Kimodo clips, 13 exceed 75° of head yaw and 7 reach ±180°, where the Euler
  yaw also wraps (`headYaw` jumps +3.6 → −3.6 in one frame). Unmeasured what the
  MetaHuman does there. Procedural test 4 decodes with the same linear model, so it
  passes regardless. Needs a `ue_head_probe.py` stage at 90/135/180° before deciding
  (cap the yaw, keep heading near the camera, or rely on Unreal if it is linear).
  2026-10-13, by eye: a head at ~85° and a full turn through ±180° looked right in
  Unreal, no flip at the wrap - so likely linear.
- **Generated-motion head: the pipeline is exact, the look is Kimodo's (2026-10-13).**
  A recorded run showed chin-up standing, an upright face while hunched, a look back in
  a turn and a collar fold. Measured: the face channel's head pitch equals Kimodo's own
  (from `posed_joints`, independent of the retarget) within 0.1-0.5°; the T-pose
  reference is level (median +5.5° over 133 clips); the camera stood at chest height.
  The collar fold was seen with the actor on Use Live Link (Manny's neck lengths, see
  "MetaHuman setup") - likely that, re-judge on the working setup. Proposed fixes A-D
  (regression check, eye-height camera, optional head-pitch limit layer, neck-seam
  probe) are in `mirroring\README.md` §10, awaiting Malte.
- **MetaHuman setup, follow-ups (2026-10-15, `TODO.md` §9):** make the editor
  viewport work without Play (*Update Animation In Editor* in the construction
  script); re-run `ue_head_probe.py --measure` on the working setup (head curves still
  absolute, 50°/unit?); re-judge the collar fold and the neck seam there.
- **Playback layers deferred from v1:** re-centring + heading alignment (the face-channel
  `head_rotation` must be rotated by the same yaw, or the head disagrees with the body),
  per-bone crossfade, idle loop, stage box.
- **Ear/nose fallback head aim, now load-bearing.** Head rotation depends entirely on
  the face mesh, which is lost when the performer turns away. Blend to an aim from the
  pose model's `LEFT_EAR`/`RIGHT_EAR`/`NOSE` as face confidence drops, reusing the
  occlusion-gating hysteresis. Record a 360° turn first so the dropout point is
  measured, not guessed.
- **Head is still a bit wobbly live.** The conversion is exact, so the jitter comes
  from the face-mesh basis frame to frame and/or smoothing. Measure on a recording
  before tuning. First candidate: a One Euro landmark filter (Dollars' parameters,
  see "Lessons from Dollars MONO").
- **Solver proposals from the Dollars analysis (await approval):** One Euro landmark
  filter; leg length-ratio gate + whole-chain smoothstep recovery; pitch-only neck
  share with spine counter-rotation; curved spine; continuous visibility weights blending
  to rest with the 20° angle override. Each needs a before/after measurement on
  `recordings\`, and the leg gate needs a leg-out recording (`TODO.md`).

### For you (Malte)

**Kept in `TODO.md`** (module root), with the exact commands for each step: publish
the branch, pull on the Spark and create its venv, run the GUI for real, delete the old
venvs, plus the older items (solver test in UE, occlusion clip, HF access, direct-port
check). Keep that file the single list: add new to-dos for Malte there, with commands,
and remove what is done.

### Not started

- **ARDY-Core streaming (Phase 2).** Autoregressive, ~33–63 ms per step, mid-motion
  prompt changes. Needs a persistent Windows-initiated connection and a 150–250 ms
  jitter buffer while relayed (not 2–3 frames). 20 fps source, slerp up to 60 Hz.
- **Mixer with the webcam lane (Phase 3).** Proxy that blends the conductor's packets
  with the generated pose per body region ("AI body, webcam face and hands").
- **ARDY-SOMA (Phase 4).** Unreleased; reuses the Kimodo SOMA table when it ships.
- **Distortion layer.** The tracking artefacts (dead head, twisted fingers) are wanted
  as *art-directable* effects. Decision: keep the solver clean, add distortion
  downstream: geometric distortions in Unreal (Control Rig node or Transform (Modify)
  Bone **after** the retarget), tracking-failure distortions as an optional module
  between `pose_solver` and the OSC encoder, off by default; driven live over a second
  OSC address space on the existing `UOSCServer`. Tag the current commit before fixing
  anything else; some artefacts are emergent and will not reproduce procedurally.
- **Root translation (live lane): v1 built and verified live 2026-10-15** (Malte: works
  in Unreal; branch `feat/root-translation`). `cv2.solvePnP` (SQPNP) of the pose's world landmarks against its
  image landmarks (face + shoulders + hips, 0-12/23/24, confidence >= 0.5, >= 6 points),
  method and measurements in `UnityMediaPipePose_Findings.md` §7. In `pose_solver.py`
  ("root translation"); `solve()` / `update_calibration()` take an optional
  `image_landmarks` keyword - without it the output is bit-identical (asserted, 2g).
  `conductor.py` was edited for this, approved by Malte: it passes `frame.landmarks` and
  has `--no-root-translation`. **On by default.** X/Y only; Z stays with ground lock
  (now a live toggle). Origin = first frame, then Calibrate upright (30-frame mean) or
  Re-centre. Stride scale = Manny hip height / performer's (at calibration, ~1.09 on
  the recordings). FOV setting (default 80 deg = f 0.6·W) + gain; step limit 20 cm/frame.
  Lost hips: frozen. GUI Tracking tab: on/off, ground lock, gain, FOV, Re-centre.
  Measured on rest.npz: 0.22 cm sideways / 1.16 cm depth jitter (std).
  **Deferred:** glide to the origin when the hips are lost (TODO in the code, Dollars
  S5/S9); jump mode (needs `recordings\root_jump.npz`); One Euro filter; camera-pitch
  levelling; absolute depth (FOV is a guess - a tape-grid recording would fix it, an
  ML focal-length estimate is assessed in `TODO.md` §8); watch for the off-axis turn
  (findings §7.7) once the character travels sideways. Open steps: `TODO.md` §8.
- **Face crop experiment.** Reinstate `head_pose_capture.py` on a crop around the
  pose-derived head. Only if the landmark-derived basis proves fragile.
- **Knees converge.** The character's stance is narrower than the performer's (~0.65
  knee/hip ratio). Not investigated.
- **Lean calibration with a turned torso** (see Calibration).
- **MetaHuman neck seam.** The head curves also move the Body mesh's `neck_01` (up to
  13° for a 50° pitch) while the Face mesh's barely moves. Possible visible seam.
  Measured on the Use Live Link setup; re-measure on the working one first.
- **Benchmark Full Body IK vs Body Mover + Limb IK** for the Manny → MetaHuman retarget.
- **Cleanup, done 2026-10-09** (`_old\README.md`): the unused JSON protocol, the
  pose-only model, the stale `ue_plugin/` copy and the old Kimodo pipelines are archived.
  `mediapipe_pose_osc_protocol.py` followed on 2026-10-16 with the dead code in
  `conductor.py` that used it; `mediapipe_pose_capture.py` stays (the pose data model).
  The live plugin is at
  `project_kaspar\modules\kai-avatar-ue-5.8\Plugins\MediaPipeLiveLink`; edit C++ there.

## Code standards

- Python 3, type hints, dataclasses for frame/transform structs.
- Comments explain *why*, especially where a non-obvious convention is load-bearing,
  and record what a number was measured from rather than asserting it.
- **Prefer measuring over guessing.** When a pose looks wrong, compute the error
  against ground truth before changing any math. Every fix in the solver was found
  that way, and two of them (the thumb, the lean reference) were invisible until the
  ground truth was made independent of the solver.
- Network code: explicit timeouts everywhere, no blocking call on the player thread,
  errors surfaced as readable one-line messages, never a traceback in the middle of a
  performance. Two measured traps: over `ssh -L`, a stopped service looks like
  "accepted and closed", not "refused" (refused = tunnel down); and on Windows a
  refused localhost connect takes 2.05 s, so timeouts shorter than that report a
  timeout instead.