# project_kaspar — MediaPipe live mocap + Kimodo generated motion → Unreal Engine

**Project:** project_kaspar

**Status (2026-10-15):** both lanes work end to end; the live lane now has root
translation (the character follows you around the room). On the MetaHuman, run
Unreal in **Play (PIE)** with the actor's *Use Live Link* off - see §6 for why, and
for the "sinking head" it fixes.

- **Live capture** (§2–8): one webcam drives face (ARKit blendshapes + head
  rotation), full body pose, and finger tracking on Unreal Engine 5.8's "Manny"
  mannequin in real time, and from there a MetaHuman (`BP_NewMetaHumanCharacter`,
  §6). Head rotation reaches the MetaHuman through the Live Link Face channel,
  driven by the solver's face-mesh head basis and verified in the engine.
- **Generated motion** (§9): type a prompt on the laptop; NVIDIA Kimodo generates
  the motion on the DGX Spark; the clip is cached, retargeted onto Manny on Windows
  and played into Unreal through the **same** two channels. Verified driving the
  MetaHuman. Since 2026-12-14 consecutive clips are chained (each continues the end of the
  one before it), so the Queue, the Sequencer and the REPL play without cuts
  (`docs\seamless-motion-queue.md`).

**Target engine:** Unreal Engine 5.8

## 1. Goal

Drive a character from two independent motion sources at once:

- **Live capture** *(done)* — a webcam feed processed through Google
  MediaPipe (face + body + hands)
- **Generated motion** *(Phase 1 done)* — NVIDIA Kimodo (SOMA skeleton) clips,
  generated on demand on the DGX Spark from a text prompt, cached on disk so they
  also form an offline library. Real-time streaming generation (ARDY) is a later
  phase.

Both reach the same character through one coherent custom Live Link pipeline: they
meet at a single seam, a list of 60 Manny `BoneTransform`s per frame plus a head
rotation, and everything downstream of that seam is shared. Everything below
describes what is actually implemented, not what is planned. Both lanes send to the
same ports but each to its own Live Link subjects (2026-10-16; names in
`live_link\subjects.py` at the module root, see CLAUDE.md, "Live Link subjects per lane"), so
`conductor.py` and `procedural_conductor` may run at the same time; Unreal picks or
mixes the subjects. Inside the GUI too: both lanes run at once, each with its own
Stop/Resume sending (§2, the status report).

## 2. Current pipeline (live lane)

(The generated-motion lane is §9. Both lanes meet at the same seam, the 60
`BoneTransform`s + head rotation handed to the two encoders below, so §2's wire
formats and §5–6 apply to both.)

```
webcam (cv2, MJPG, up to 4K)
  └─ conductor.py            owns the one shared camera, the detector, the
     │                       solver, EMA/NLERP smoothing, debug overlay, and
     │                       both UDP sockets. Nothing else touches the camera
     │                       or a socket directly.
     │
     ├─ mediapipe_holistic_capture.py   HolisticLandmarker, ONE inference pass
     │     │                            covering pose + face + both hands
     │     ├─ PoseFrame   (33 world landmarks)
     │     ├─ FaceFrame   (52 ARKit blendshapes + face mesh landmarks)
     │     └─ HandsFrame  (21 landmarks x 2 hands, world + image space)
     │
     ├─ head_pose_capture.py           DISABLED (commented out, kept on purpose -
     │                                 see CLAUDE.md). It never detected the face
     │                                 at performance distance; head rotation now
     │                                 comes from pose_solver's face-mesh basis.
     │
     ├─ pose_solver.py                 pure math - no MediaPipe/camera code,
     │     │                           just landmarks in, BoneTransforms out
     │     ├─ PoseSolver.solve(pose, face_mesh, ...)            → 22 body bones
     │     │                           + PoseSolver.head_rotation (face channel)
     │     └─ PoseSolver.solve_hands(pose_lm, L_hand, R_hand)    → 19+19 finger bones
     │          │
     │          └─ live_link\pose_osc.py → OSC /kai/pose/Kai_LiveTracking, UDP 9001
     │               └─ MediaPipeLiveLink (UE5 C++ ILiveLinkSource - see §5)
     │
     └─ live_link\face.py              Holistic blendshapes + head curves from
           │                           head_rotation_to_curves(PoseSolver.head_rotation)
           └─ UDP 11111 (raw, not OSC) → Epic's stock "Live Link Face" plugin
```

Per frame, pose is solved and sent **before** the face packet, because the
face packet's head channels come from that same solve.

`mediapipe_pose_capture.py` is not a detector any more - after the Holistic
migration it's just the shared data model (`PoseLandmark` enum, `PoseFrame`
dataclass) that `pose_solver.py`, `mediapipe_holistic_capture.py` and
`conductor.py` all import, so none of them can drift out of sync on landmark
order or field names.

### Wire formats

- **Face → UDP 11111.** Not OSC - Epic's own proprietary 61-float packet (the
  same one the iOS Live Link Face app emits), reimplemented in
  `live_link\face.py`. 52 ARKit blendshapes + headYaw/Pitch/Roll + 6
  always-zero eye-rotation channels (MediaPipe gives eye-look blendshapes, not
  a separate eye bone rotation). Consumed by the stock Live Link Face plugin -
  zero custom UE code on this side. On a MetaHuman these head curves are the
  ONLY route to the visible head (the body stream's `neck_02`/`head` never
  reach it). Measured in UE 5.8 with `tests/ue_head_probe.py --measure`:
  the curves set `neck_02` + `head` to an **absolute** component-space
  rotation (the torso underneath is ignored), 50° per unit on every axis,
  linear to at least 75°; `headYaw` + turns the head to the character's left,
  `headPitch` + looks up, `headRoll` + tips the top of the head to the
  character's right; composed pitch · roll · yaw (yaw applied first).
  `head_rotation_to_curves()` encodes exactly that, from the head's full
  rotation (torso included). Smoothed with the pose alpha, so it can't lag the
  body stream by a different amount, and held independently of the
  blendshapes, so a face-mesh dropout doesn't freeze it.
- **Pose + hands → OSC `/kai/pose/<Subject>`, UDP 9001** (`Kai_LiveTracking` for this
  lane; the plugin makes one Live Link subject per name). One message per frame:
  `[present (1.0/0.0), then 7 floats per bone (position x/y/z, rotation
  x/y/z/w)]` for all 60 bones (22 body + 19 left-hand + 19 right-hand,
  fixed order) = `1 + 60*7 = 421` floats, **always** that length - even while
  holding last-valid data with `present=0.0` - so the C++ side never has to
  handle a variable-length packet.

### Running it

```powershell
..\venv\Scripts\python.exe conductor.py --debug --camera 1
```

Needs `holistic_landmarker.task` next to `conductor.py` (download link in
`mediapipe_holistic_capture.py`'s docstring). `face_landmarker.task` is only
needed if `head_pose_capture.py` is ever reinstated (nothing loads it today). Run
from `mirroring\`: the model paths are relative to the working directory. The venv is
the module's single one at the root (`..\venv`, created from `..\requirements.txt`).
In the debug window, press `c` while standing upright to calibrate (a 3 s
countdown, then lean and neutral head pose averaged over 30 frames), `Esc` to
quit. MediaPipe's forward-lean bias is not constant across setups (~18° in
early sessions, ~7° in the current recordings) - always calibrate.

### Recording + offline solver checks

```powershell
..\venv\Scripts\python.exe conductor.py --debug --camera 1 --record recordings\rest.npz
..\venv\Scripts\python.exe tests\solver_checks.py              # runs on every recordings\*.npz
```

`--record` dumps the raw (pre-solve, pre-smoothing) landmarks of the session on
exit (`landmark_recorder.py`); `head_ypr_deg` is still written, as NaN, so every
recording keeps one layout. `recordings\trims.json` cuts the walk to and from
the laptop out of each clip. `tests/solver_checks.py` needs no camera. Asserted
(exit code 1 on failure): rest-pose identity, bind-pose FK, timed calibration,
occlusion gating (including the `solve()` + `solve_hands()` call pattern
`conductor` uses), ground locking, the face-channel head round-trip through the
wire with the torso turned (2e), and that the head channels actually move on
real captures (2f). Reported: absolute per-bone direction error on each
recording. Ground truth uses an anatomical MediaPipe→Manny joint mapping - and,
for the head channel, the MetaHuman's measured behaviour - written out
independently of the solver's own tables, so a mis-mapped bone shows up as error
instead of passing by construction.

### Unreal probe (`tests/ue_head_probe.py`)

Streams known Body + Live Link Face inputs to a running editor, stage by stage
(rest, turned head, turned torso, each head curve ±, all three combined).
`--measure` reads the MetaHuman's bone rotations back over the editor's Python
remote execution (Project Settings → Python → Enable Remote Execution) and
prints them against the rest stage, so questions about what Unreal does with a
signal are answered with numbers rather than by eye. Stop `conductor.py` first -
both send to the same ports.

`--inspect` (2026-10-15) reports, for every MetaHuman in the level, each skeletal
mesh component's AnimBP, mesh, scale and leader pose, and each neck/shoulder bone's
current **length against that mesh's own reference length**, plus the head's height
above the shoulders and the Body/Face joint distance. A ratio far from 1.00 means
something overwrites bone translations (§6.3). `--inspect --no-stream` sends nothing
and inspects whatever is driving the character right now. Reads only.

Or drive both lanes from a GUI instead of the terminal (from the module root; `gui.py`
and the shared `live_link\` encoders live there, not in `mirroring\`):

```powershell
.\venv\Scripts\python.exe gui.py
```

### GUI control surface (`gui.py`)

One Tkinter window with two tabs: the Tracking tab is the webcam lane, the Prompt tab
the generated-motion lane (§9). The tabs are views only (2026-10-16): both lanes run and
send at the same time, each to its own Live Link subjects, and a status report along the
bottom says, per lane, what it sends to where, with a Stop/Resume sending button. The
GUI reimplements no tracking, solving, retargeting or network
logic: it drives a `Conductor` through its constructor and public attributes, and the
procedural lane through the same pieces the CLI uses. `python conductor.py --debug
--camera 1` and `procedural_conductor` keep working exactly as before.

#### Tracking tab

- **Live pane** shows the same annotated frame `conductor.py`'s own debug
  window would. The window **height follows the camera's aspect**: at a given
  width a 4:3 camera gets a taller window than a 16:9 one, so the frame fills
  its pane with no letterbox bars and is never cropped (only ever scaled to
  fit, and redrawn when the pane resizes). Only the width is user-resizable;
  a window that would run off the screen is narrowed instead. Above the pane:
  the **camera index** (restart-required), then the debug-overlay and FPS
  toggles. Below it: run status, **POSE / FACE tracking status** (green/red,
  the same state the overlay burns into the frame), and a rolling FPS readout
  measured from frames actually received.
- **Live controls** (applied by assigning straight onto the running
  `Conductor`, no restart): face and pose **smoothing**, shown as 0 = raw up
  to 0.99 = smoothest and sent as the inverted EMA alpha (pose smoothing also
  covers both hands and the face channel's head rotation), the
  **Calibrate upright** button (`pose_solver.begin_calibration()`, same as
  `c` in the plain debug window: a 3 s countdown drawn big into the video
  pane, then the lean and the neutral head pose averaged over 30 frames), and
  the torso lean offset it fills in, which can also be set by hand. The lean is
  measured relative to Manny's own rest torso (5.8° off vertical), so
  calibrating on a performer who matches the rig is a no-op.
- **Restart-required controls**, grouped under a collapsible, scrollable
  **Advanced** section (collapsed by default): capture resolution, model
  path, face/pose target IP:port (shared by both lanes), and Holistic confidence thresholds.
  Changing any of these (or the camera index) while running marks the panel
  dirty and enables **Apply & Restart** instead of silently doing nothing.
- **How it gets frames out and stops cleanly**, since `Conductor` owns the
  camera and calls `cv2.imshow`/`cv2.waitKey` itself: `gui.py` monkeypatches
  the shared `cv2` module (`imshow` → push onto a `maxsize=1` queue,
  drop-when-full; `waitKey` → returns Esc once a `threading.Event` is set,
  reusing `Conductor.run()`'s own existing exit path instead of inventing a
  new one; `namedWindow`/`resizeWindow` → no-ops) before ever constructing a
  `Conductor`, and runs `Conductor.run()` on a daemon thread, joined with a
  timeout (on a background thread, so the window never freezes) on
  Stop/restart/window-close so the camera is never left held by
  an orphaned thread.
- `mediapipe_holistic_capture.py` takes the confidence thresholds as optional
  constructor kwargs, all defaulting to `0.5`. (`head_pose_capture.py` has the
  same, unused while it is disabled; its GUI fields are commented out with it.)
- Needs `Pillow` (`PIL.ImageTk`), in `requirements-gui.txt`.

#### Prompt tab

- **Prompt** entry + Generate (Enter works; inline `/s 25 /t 4 /seed 7|random` too,
  exactly as in the REPL). A bad option is a one-line message under the entry.
- **Now playing**, highlighted: badge, prompt, seed · length · steps, its generation
  time, pass number and a progress bar for the current pass.
- **Queue**, in play order: GENERATING (with a live `generating… 3.2 s` counter),
  WAITING (`2nd in line`: one request is in flight at a time), READY. ▲▼ reorder ready
  clips, Remove / Clear drop them (a clip that is generating still lands in the cache),
  Next cuts to the next clip, Stop playback ends the session.
- **History** of the session (played, not played, failed, cancelled) with Replay - a
  replayed prompt is a cache hit.
- **Library**: the cache, newest first, with each clip's original generation time;
  double-click to queue. **Play file…** plays a BVH (either Kimodo convention) or NPZ.
- **Spark indicator**: `/health` every 5 s while the tab shows - green idle, amber busy
  or loading, red with the one-line reason (tunnel down, service down, timeout).
- **Generation time** everywhere: a fresh clip shows the Spark's GPU time + link time
  (+ queue time if it waited for the GPU); a cached clip shows its original GPU time and
  date, read from the `generation_s` / `created` the Spark writes into every NPZ.
- **Parameters**, with their defaults shown; every CLI option is there:

  | GUI | Default | CLI | When it applies |
  |---|---|---|---|
  | Length (s) | 9 (max 10) | `--seconds` / `/t` | next prompt |
  | Denoising steps | 33 | `--steps` / `/s` | next prompt |
  | Seed + random | 0 | `--seed` / `/seed` | next prompt |
  | Loop | **on** (as the REPL; the CLI's one-shot plays once) | `--loop` | live |
  | Stay in place | off | (Phase 0's `--root in-place`) | clips finishing after the change |
  | Speed | 1.0 | `--speed` | from the next clip |
  | Advanced: Spark URL, timeout, cache dir, model, send rate, head channel, dry run | as the CLI | `--spark-url --timeout --cache-dir --model --rate --no-face --dry-run` | **Apply** |

  "Stay in place" pins the pelvis X/Y to the clip's first frame (height kept), so a
  travelling clip loops on the spot; rotations and the head channel are untouched. With
  loop off, the player sends present=0 after the last clip instead of freezing on it.

Since 2026-12-09 everything above is the Prompt tab's **Queue** sub-tab. Next to it:

#### Sequencer sub-tab (`gui_sequencer.py`, 2026-12-09)

A timeline of prompts, played in order on the same player (subject `Kai_ProceduralGen`),
cache and Spark settings as the Queue.

- **Timeline**, left to right with a horizontal scrollbar: one block per prompt, packed
  end to end, as wide as its length (max 10 s), titled by the prompt, with an ID
  `#xxxxxx` (the first 6 hex of the clip's cache key: the same clip reads the same
  everywhere and in every session). Drag blocks to reorder; Delete removes; double-click
  edits; right-click: play from here, edit, retry, delete. A playhead follows the block
  on air.
- **Play** generates the first block (or takes it from the cache) and plays it; the
  rest is generated in the background, in timeline order, one request at a time.
  **Continue** cuts to the next block at once. **Auto-continue** (on by default): the
  next block follows at the end of the current pass; off, the current block loops until
  Continue. **Loop sequence** (on by default): after the last block, the first; off, the
  last block plays once and Unreal holds its last frame (present=0). **Stop** ends the
  sequence the way Stop playback does. If the next block is not generated yet, the
  current one loops until it is. A failed block is skipped.
- **Save… / Load…**: the sequence as JSON (`assets\kimodo\sequences\` by default) - the
  blocks' requests (prompt, seed, frames, steps, model) and the three settings, no motion
  data: the clips come from the cache, or are generated again identically.
- **New block**: prompt and duration; **Send to timeline** appends a block and generates
  nothing. Advanced (collapsed): steps, seed (+ random), stay in place.
- **Generated motion**: every clip in the cache as a tile with its ID, newest first, with
  a filter. Drag a tile into the timeline (double-click appends it): a cache hit, no Spark.
- **One player, the last one used wins:** Play in the Sequencer ends the Queue's session;
  queuing a clip in the Queue ends the sequence (its block on air loops until that clip
  takes over).
- Seamless (2026-12-14): each block is generated to continue the block before it; with
  *loop sequence* the last block ends on block 1's first frames. With auto-continue off every
  block starts and ends on block 1's first frames, so it loops onto itself and Continue (at
  the end of the pass) is seamless too. A change in order or mode generates the affected
  blocks again; the block on air is never replaced. IDs are the chained clips' cache keys.

#### The status report: both lanes, each muted on its own (2026-10-16)

- **Both lanes run at once.** The camera has Start/Stop (Tracking tab); the player runs
  from window start to close and has Stop playback (Prompt tab). Neither stops the other.
- **Stop sending** mutes a lane without stopping it (the camera and solve, or the
  player's clock and queue, run on). The frame or tick it takes effect, the lane's last
  pose sent goes out once more with present=0, so its subject holds that frame; then
  nothing, the face channel included (Unreal keeps the last expression). **Resume
  sending** continues with present=1 from wherever the lane is by then. The mute
  survives a camera restart or a player restart.
- **Stopping a lane** leaves the same held frame: camera Stop sends the conductor's
  last pose with present=0 (Conductor sends nothing when it stops), the player its own
  on stop and after the last clip with loop off - unless the lane was muted and is
  already holding.
- **Stop playback:** the playing clip ends; ready clips are "not played"; waiting
  requests are cancelled before they are sent; **a request in flight finishes into the
  cache but is not played**. All of this runs off the Tk thread; `tests\gui_checks.py`
  (module root) checks it offline (§9.13).

### Orphaned files, kept but not live

- `head_pose_capture.py` - **disabled on purpose, not dead**: commented out at
  every call site (`conductor.py`, `gui.py`) with a pointer to CLAUDE.md. Its
  standalone FaceLandmarker never detected the face at performance distance,
  but it is the seed of the face-crop experiment (§10): run on a crop around
  the pose-derived head, it would recover `output_facial_transformation_matrixes`,
  the one thing Holistic can't provide.
- `mediapipe_pose_osc_protocol.py` - archived to `_old\mirroring\` on 2026-10-16,
  together with the dead code in `conductor.py` that was its only user.
- Archived to `_old\mirroring\` on 2026-10-09 (see `_old\README.md`):
  `live_link_pose_json_protocol.py` (imported nowhere), `pose_landmarker_full.task`
  (loaded by nothing) and the stale `ue_plugin/` copy - the plugin is built from
  `project_kaspar\modules\kai-avatar-ue-5.8\Plugins\MediaPipeLiveLink` (see §5); edit the C++ there.

## 3. Why two transport lanes instead of one

**Face rides a shortcut that already exists.** Epic's stock "Live Link Face"
plugin listens for a fixed, proprietary 61-float UDP packet - the same format
the iOS Live Link Face app emits, based on ARKit's standardized 52-blendshape
set. Because that schema is standardized, a fixed listener can exist at all.

**Body (and now hands) have no equivalent shortcut.** There's no standardized
schema for full-body skeletons the way there is for ARKit blendshapes - rig
joint counts and naming vary per project. Epic doesn't ship a plug-and-play
body listener, so pose+fingers (and, eventually, Kimodo/SOMA) both need a real
custom `ILiveLinkSource` regardless of wire format.

## 4. Why OSC for the custom lane

Not a universal "OSC beats JSON" claim:

1. **Kimodo/SOMA already emitted OSC** in the earlier service experiments
   (now `_old/pipeline-network-osc/`) - standardizing the pose lane on OSC meant one parser
   in the plugin instead of two. As built, the generated-motion lane (§9) does not
   stream from the GPU machine at all: it retargets on Windows and sends the very
   same 421-float packet as the webcam lane (to its own subject, `/kai/pose/
   Kai_ProceduralGen`), so the plugin has exactly one format to parse.
2. **Ecosystem compatibility** - OSC is the common language of
   real-time/show-control tooling (lighting, TouchDesigner, etc.), which may
   matter for a live theatrical context later.

JSON was a fully legitimate alternative (DollarsMoCap's trial plugin streams
body data as plain JSON with no measurable parsing bottleneck) - Epic ships
`Json`/`JsonUtilities` exactly as readily as `OSC`. If Kimodo's OSC output
weren't already a given, JSON would be an equally reasonable choice.

## 5. Custom `ILiveLinkSource` plugin - what's actually built

Lives at `project_kaspar\modules\kai-avatar-ue-5.8\Plugins\MediaPipeLiveLink` (this repo's old copy is
archived in `_old\mirroring\ue_plugin\` and stale - see §2). Simpler than the DollarsMoCap-derived design
originally sketched here:

- **One class, `FMediaPipeLiveLinkSource`**, implements `ILiveLinkSource` and
  `FGCObject` (to keep its `UOSCServer` alive against the garbage collector) -
  no hand-rolled `FUdpSocketBuilder` + `FRunnable` worker thread. Epic's own
  `OSC` module owns the socket and threading; the plugin just binds
  `OnOscMessageReceivedNative`.
- **All the retargeting math happens in Python, not C++.** `pose_solver.py`
  sends already-fully-solved local bone quaternions; the plugin does nothing
  more than `FTransform(FQuat(...), FVector(...))` per bone and pushes the
  frame - it never composes against a bind pose itself. (An earlier version of
  this doc described incoming quaternions as bind-pose deltas composed in
  C++ - that's not what got built, and not what `pose_solver.py`'s own history
  found correct either; see its module docstring.)
- **Multiple Subjects per Source, auto-created:** the subject name is the OSC
  address after `/kai/pose/` (no `/` allowed); `CreateSubject` is idempotent via a
  `TSet` + critical section. This is how `Kai_LiveTracking` and `Kai_ProceduralGen`
  coexist under one Source (2026-10-16); a new lane needs no plugin change.
- **Listens on `127.0.0.1` only** (2026-10-16; was all interfaces): the senders always
  run on this machine.
- **Tracking-valid flag** carried via `FLiveLinkSkeletonStaticData::PropertyNames`
  + `FLiveLinkAnimationFrameData::PropertyValues` (`"present"`), not a fake bone.
- **Target skeleton is Manny, not a MetaHuman directly** - bone names/parents
  are hardcoded (`MediaPipeBoneNames`/`MediaPipeBoneParents` in
  `MediaPipeLiveLinkSource.cpp`, 60 entries: 22 body + 38 fingers), verified
  against a `RefSkeleton` dump rather than guessed. `ExpectedArgs` is computed
  from that array's length, not hardcoded, so extending it (as the finger
  bones did) needed no other logic change.
- **Build.cs**, for reference: Public - `Core`, `LiveLinkInterface`,
  `LiveLink`, `LiveLinkAnimationCore`, `OSC`. Private - `CoreUObject`,
  `Engine`, `Slate`, `SlateCore`, `Sockets`, `Networking`, `InputCore`.

## 6. Downstream: Manny → MetaHuman

Live Link Pose drives Manny 1:1 (no retargeting); Manny is retargeted onto the
MetaHuman. Rewritten 2026-10-15 after the "sinking head" investigation: everything
below was read out of the running editor (remote execution, nothing edited) and
measured with `tests/ue_head_probe.py --inspect`.

### 6.1 The working setup

In the `KaiTracking` project, `BP_NewMetaHumanCharacter`
(`/Game/MetaHumans/NewMetaHumanCharacter/`) carries these skeletal mesh components.
The AnimBPs are the Blueprint's **component defaults**, and they are the right ones:

| Component | AnimBP | What it does |
|---|---|---|
| `MannySource` (hidden) | `SKM_Manny_Simple_LiveLink` | Live Link Pose, subject `Kai_LiveTracking` (was `MediaPipePose` until 2026-10-16), onto Manny 1:1 |
| `Body` | **`MH_LiveLink_Retarget-Manny`** (`/Game/`, K.ai's own) | retargets `MannySource` onto the MetaHuman with Epic's `RTG_MH_IKRig` (MetaHumanCharacter plugin) - the MetaHuman keeps **its own bone lengths**. Also holds the **face**: a Live Link Pose node with subject `Kai_LiveTracking_Face` (was `PythonConductor_Face`; curves only) and *Evaluate Pose Asset* `PA_MetaHuman_ARKit_Mapping` (ARKit's 52 curves → the MetaHuman's `CTRL_expressions_*` controls). References `CR_Distortion` too |
| `Face` | `ABP_Face` (Epic's) | copies the Body's pose and curves (so the expressions arrive from the Body); the mesh's own post-process `ABP_Face_PostProcess` runs RigLogic |
| `SkeletalMesh` (outfit) | none | leader pose = `Body` |

Actor settings: **Use Live Link off, Use ARKit off, Live Link Subject = None.** Then
watch it in **Play (PIE)**: body and face tracked, no distortion. Verified by Malte on
2026-10-15. Measured on that setup: every Body bone at the MetaHuman's own length
(ratio 1.000, e.g. `neck_01` 17.68 cm, `clavicle` 11.99 cm), 176 face curves on the
Body and 190 on the Face.

### 6.2 Why only in Play: "Update Animation in Editor"

In the level **editor viewport** (not Play), a skeletal mesh only animates if its
*Update Animation in Editor* flag is on. The Blueprint preview window and Play always
animate - which is why both always looked right. The flag is off by default, and the
MetaHuman Blueprint's construction script sets it from **Use Live Link**: ticking it in
Details re-runs the construction script, which resets it straight away (the "it
updates once" effect). So in the editor viewport you only see motion with Use Live
Link on - and Use Live Link brings the problem in §6.3.

Workarounds, until it is fixed in the Blueprint:

- **Play (PIE)** - works always. Use it for performances.
- Set the flag without a construction-script re-run, from Python (remote execution):
  `component.set_update_animation_in_editor(True)` on `MannySource`, `Body`, `Face`
  and `SkeletalMesh`. Holds until the next re-run (moving the actor, changing any of its
  properties, reloading the level).
- Permanent (open, `TODO.md` §9): in `BP_NewMetaHumanCharacter`'s construction script,
  set *Update Animation In Editor* = true for those four components after the Live
  Link branch, on both paths.

### 6.3 Why "Use Live Link" sinks the head

With Use Live Link on, the construction script **replaces the Body's AnimBP** (and,
with an empty subject, the Face's too) with Epic's `ABP_MH_LiveLink`. That AnimBP is
made for a Live Link subject that already *is* a MetaHuman skeleton (body + ARKit face
in one subject): it applies the subject's bones **by name, translations included**, and
it is the Blueprint's only built-in route for ARKit face curves. Fed our Manny-skeleton
subject, the MetaHuman gets **Manny's bone lengths** - no retarget happens at all:

| Bone | MetaHuman's own | With Use Live Link (= Manny's) |
|---|---|---|
| `neck_01` (from `spine_05`) | 17.68 cm | 11.89 cm - neck base 5.8 cm too low |
| `clavicle_l/r` (from `spine_05`) | 11.99 cm | 5.85 cm - shoulders 6.1 cm pulled in |
| `spine_05` | 13.48 cm | 19.44 cm |
| pelvis height | 91.52 cm | 95.93 cm |

The mesh is skinned for its own proportions, so the neck and shoulder skin bunches up
around the head: the "football player in full gear" look. It showed on webcam and
Kimodo motion alike, with the face receiver off, and never in the Blueprint preview -
all because it is a property of the placed actor, not of the motion. Choosing
`PythonConductor_Face` as the actor's subject makes it worse: the subject goes to the
**Body** only, whose `ABP_MH_LiveLink` then evaluates the face subject as its pose
source. (Editing `ABP_MH_LiveLink` itself is no fix: it is Epic's shared asset, and the
wrong component.)

How it was found, for next time (all in `tests/ue_head_probe.py`, CLAUDE.md
"MetaHuman setup"): `--inspect` compares each bone's current length with the mesh's own
reference length (rotations never change a length, only overwritten translations do);
reading the component **defaults** against the placed actors showed the swap; the
asset registry showed that only `ABP_MH_LiveLink` and our `MH_LiveLink_Retarget-Manny`
reference `PA_MetaHuman_ARKit_Mapping`. The older `--measure` reads rotations only,
which is why a sunk head passed it.

### 6.4 Who owns the head On the MetaHuman the visible head is the Face
component, and the Body stream's head rotation never reaches it - measured:
with the head turned 30° on Manny and the face curves at zero, the MetaHuman's
`neck_02`/`head` stay at 0.0°. Head rotation is therefore sent over the Live
Link Face channel (§2, wire formats). No Epic asset was edited for this; the
body stream keeps sending its own head for Manny-only and non-MetaHuman
targets. The alternative - changing `ABP_Face`'s layered-blend branch root so
the Body's head passes through - works too, but is a per-user edit to an Epic
asset (see CLAUDE.md).

**To re-verify on the §6.1 setup** (`TODO.md` §9): the measurements in this subsection
and in §2 (curves set `neck_02`/`head` absolute, 50°/unit) were taken before
2026-10-15, with the actor on Use Live Link. On the current route the face curves
reach the Face through the Body's AnimBP and `ABP_Face`'s copy; whether the head
curves behave the same there needs one `ue_head_probe.py --measure` run (in the
editor viewport with the flags of §6.2 set).

### 6.5 Retarget solver

Still open: the retarget's solver choice is a live-performance tradeoff -
**Full Body IK** gives the best proportion correction but is the most
expensive per frame; **Body Mover + Limb IK Solvers** trades some correction
for runtime cost. Not benchmarked. One Manny → MetaHuman setup serves both
MediaPipe and Kimodo (§9), since both drive the same Manny proxy.

## 7. Reference material

- **JimWest/MeFaMo and JimWest/PyLiveLinkFace** - face capture reference. Both
  archived by the owner on 2026-08-13. They use the legacy
  `mediapipe.python.solutions.face_mesh` API, deprecated in favor of the Tasks
  API after 2023 - this codebase uses the Tasks API throughout
  (`HolisticLandmarker`/`FaceLandmarker`, see CLAUDE.md).
- **DollarsMoCap (Sunnyview Inc.) trial plugin** - reviewed both its wire
  protocol and full C++ source; the patterns actually adopted (multi-subject
  auto-creation, the tracking-valid property, hardcoding Manny) are called out
  in §5, alongside where the built plugin diverged from it.
- MediaPipe's PyPI package currently supports **Python 3.9-3.12** only - no
  3.13/3.14 wheels.

## 8. Delivered so far

- **Face**: HolisticLandmarker blendshapes + head yaw/pitch/roll → Epic's stock
  Live Link Face plugin. The head curves come from the solver's face-mesh head
  basis (`PoseSolver.head_rotation` → `head_rotation_to_curves()`), converted
  to what the MetaHuman was measured to do with them (§2). Verified end to end
  in UE 5.8: turned and leaning torsos with turned heads put the MetaHuman's
  head on target to 0.000°. This replaces the second FaceLandmarker pass
  (`head_pose_capture.py`, now disabled), which at performance distance
  detected the face on 31 of 652 frames (Holistic: 597) - Live Link Face's
  head rotation had been pinned at zero for the whole project.
- **Body**: `pose_solver.py`'s `solve()` - per-bone minimal-swing rotation
  from rest direction to measured direction, converted to parent-local in
  Unreal's component space. 22 bones, verified against three acceptance tests
  (see CLAUDE.md).
- **Head (body stream)**: `neck_01`/`head` get a full orientation (yaw, pitch
  and roll) from the Holistic face mesh (cheek extremes + eye corners for the
  side axis, forehead→chin for up), split 40/60 between neck and head, held
  across face dropouts. "Calibrate upright" also records the neutral head pose,
  which both lanes share: after calibration the head sits in line with the
  torso. Chosen over the pose model's own ear/nose points by measurement: those
  caught ~8° of a ~37° head turn. On a MetaHuman the Live Link Face lane owns
  the visible head (§6); this body-stream head drives Manny.
- **Hands (wrist orientation)**: `hand_l`/`hand_r` come from a full palm basis
  (wrist→middle MCP, plus the palm normal from the index/pinky MCPs), built with
  the identical formula from the rig's rest hand so geometric offsets cancel.
  This is what makes wrist ROLL observable at all - a swing aim leaves rotation
  about the bone axis free, and the fingers were inheriting the torso's roll.
  Half the wrist's twist is passed back to `lowerarm_*`, so pronation comes from
  the forearm instead of snapping at the wrist (`FOREARM_TWIST_SHARE`). Falls
  back to the old pose-INDEX aim per hand when that hand isn't tracked.
- **Ground locking**: the pelvis height is derived each frame so the lower foot
  sits on the rig's own floor (the ball of the foot at 0.75 cm in bind), instead
  of being pinned at `pelvis_default_height_cm`. MediaPipe's world landmarks are
  hip-centred, so hip height carries no information and the pinned version let
  the feet sink up to 2.7 cm while merely standing, more with any crouch. The
  rest pose still reproduces the bind pelvis height exactly.
  `PoseSolver(ground_lock=False)` restores the old behaviour. Known limits: a
  real jump reads as grounded, and while both feet are occluded the height comes
  from their held pose.
- **Occlusion gating**: MediaPipe never reports "I can't see that limb" - it
  invents a plausible landmark and lowers `visibility`/`presence`. Each aimed
  bone is gated on the lowest of those across its own landmarks: below 0.5 it
  holds its last trusted pose *relative to the torso* (so an occluded limb
  still travels with the body), and resumes above 0.65, easing back over 8
  frames (live, too: the hold used to step twice per frame under `conductor`,
  halving that, until fixed and covered by a check). Entering the hold is instant - the held pose is where the character
  already is, while blending in would show a frame of the invented one. On the
  recordings this engages on feet/calves for 17-22% of frames and cuts their
  frame-to-frame jitter ~25%; arms and torso never drop below threshold.
- **Fingers**: `pose_solver.py`'s `solve_hands()` - the identical technique
  extended one layer past hand_l/hand_r, verified against a real
  `RefSkeleton` dump of Manny's finger rig (19 bones/hand: metacarpal + 3
  phalanges x 4 fingers, 3 phalanges for the thumb). Every phalanx joint
  round-trips to 0.000° error in the bind-pose test; metacarpals carry a
  few degrees from a disclosed, accepted approximation (no MediaPipe landmark
  sits at each finger's individual palm offset - see `pose_solver.py`).
- **Custom UE5 plugin** (`MediaPipeLiveLink`, §5) - built on Epic's `OSC`
  module, dynamic bone count, multi-subject-ready, driving Manny live.
- **Debug overlay** - full pose/face-mesh/hand landmark drawing, tracking
  status per channel, live torso-lean readout + one-key calibration.
- **GUI control surface** (`gui.py`, §2) - one Tkinter window for both lanes. Tracking
  tab: drives a `Conductor` (window height fitted to the camera's aspect, camera index
  in the video toolbar, POSE/FACE tracking status, smoothing sliders reading 0 = raw,
  calibration up front, a scrollable restart-required Advanced section, clean
  Start/Stop with no orphaned camera handles). Prompt tab (2026-10-09): prompt, now
  playing, editable queue, history, cache library, Spark indicator, generation time per
  clip. Since 2026-10-16 both lanes send at once, each muted from the status report.
- **Unreal head probe** (`tests/ue_head_probe.py`, §2) - known inputs in,
  MetaHuman bone rotations read back out of the editor.
- **Generated-motion lane, Phase 0 + 1** (§9) - Kimodo SOMA77 clips retargeted onto
  Manny with the solver's own technique (bone directions exact against the source,
  head and root motion included); saved BVH clips play offline; prompts typed on the
  laptop are generated on the DGX Spark, cached, checked and played into Unreal
  through the unchanged encoders, plugin and MetaHuman setup. 56 offline acceptance
  checks, including a real Kimodo clip; 34 more for the GUI's two lanes.

## 9. Generated-motion lane: Kimodo on the DGX Spark

A text prompt typed on the laptop becomes motion on the MetaHuman, with the GPU work
on the DGX Spark and every piece of Manny knowledge on Windows. This section follows
one prompt through every stage. Code lives in two folders at the module root:
`remote_kimodo_service/` (service, NPZ contract, client, cache, adapter, player) and
`procedural_animation/` (BVH reader, skeleton tables, the retarget, the CLI, tests).
`remote_kimodo_service/README.md` is the short operator's guide; this is the full
explanation.

### 9.1 The whole picture

```
 DGX Spark "kaspar" (GB10, aarch64)          Windows laptop (root venv, no torch)                          Unreal 5.8
┌─────────────────────────────────┐        ┌───────────────────────────────────────────────────────┐     ┌──────────────┐
│ kimodo_service.py  (FastAPI)    │        │ procedural_conductor.py                               │     │ MediaPipe-   │
│  127.0.0.1:9000                 │  SSH   │  main thread: REPL  ─┐                                │     │ LiveLink     │
│  Kimodo-SOMA-RP-v1.1, warm      │ tunnel │                      ▼ prompt queue                   │ OSC │ plugin       │
│  asyncio.Lock: one at a time    │◄──────►│  "generation" thread:                                 │9001 │  → Manny     │
│  POST /generate → NPZ bytes     │ HTTP   │   clip_cache ─hit─┐                                   │────►│  → IK Retarg.│
│  GET  /health                   │        │   kimodo_client ──┴► kimodo_contract.unpack           │     │  → MetaHuman │
│  in-memory result cache (32)    │        │   → kimodo_adapter (FK self-check, Root, m→cm)        │ UDP │              │
│  timing_log.txt                 │        │   → Retargeter.retarget_globals → RetargetedMotion    │11111│ Live Link    │
└─────────────────────────────────┘        │   → clip_cache.put → player queue                     │────►│ Face → head  │
                                           │  "LoopPlayer" thread, 60 Hz:                          │     │ (ABP_Face)   │
                                           │   sample(t) → 60 BoneTransforms + head rotation       │     └──────────────┘
                                           │   → LiveLinkPoseOSCEncoder / LiveLinkFaceEncoder      │
                                           └───────────────────────────────────────────────────────┘
```

Design rules behind this shape (measured reasons in
`docs/remote-kimodo-streaming.md`):

- **Windows asks, the Spark answers.** Every connection starts on the laptop, so no
  firewall rule is needed anywhere and it works from any network.
- **The network never touches the real-time path.** A whole clip is fetched, checked
  and retargeted before the player ever sees it. A slow or dead link delays the *next*
  clip; it can never make the current one stutter. Unreal only receives packets from
  `127.0.0.1`, exactly as with the webcam lane.
- **The Spark sends raw Kimodo data and knows nothing about Manny.** The retarget,
  its tables and its tests all stay on Windows. Streaming swizzled per-bone
  quaternions from the GPU machine straight into Unreal is what failed in the earlier
  attempts (`procedural-animation.md` §3).
- **Every clip is cached.** If the Spark is down, the cache is the library.

### 9.2 Running it

**On the Spark** (once per session, in your own SSH login):

```bash
cd ~/project_kaspar/modules/kai-avatar-animation && git pull
cd remote_kimodo_service
venv/bin/python kimodo_service.py
```

It loads the model (~25 s) and prints `Model loaded`. It runs in the foreground and
stops when you log out or press `Ctrl+C`, on purpose: no tmux, no systemd, no
auto-restart. `remote_kimodo_service/venv` is the service's own venv; how to create it
(CUDA torch first, the prebuilt scenepic wheel from `~/wheels`, then Kimodo from the
aarch64-patched `~/kimodo-src`, then the pinned
packages) is in `remote_kimodo_service/requirements.txt`. Until it exists, the old one
works: `../pipeline-network-osc/venv/bin/python kimodo_service.py` (untracked, so it
stayed at that path when the old pipeline moved to `_old/`).

**On the laptop, the tunnel** (a second PowerShell window, left open):

```powershell
ssh -N -L :127.0.0.1:9000 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 etlam@100.83.6.8
```

The service listens only on the Spark's own loopback, so nothing on the Spark's
network can reach it. `-L` makes that port appear on the laptop as `127.0.0.1:9000`,
carried inside the SSH connection. After the password it prints nothing; that is the
working state. `curl.exe -s http://127.0.0.1:9000/health` checks the whole chain.

**On the laptop, play** - either in the GUI (`.\venv\Scripts\python.exe gui.py` from
the module root, Prompt tab; it stops the webcam lane itself), or from the command line
(from the module root; stop `conductor.py` first):

```powershell
# REPL
.\venv\Scripts\python.exe -m procedural_animation.procedural_conductor
# one shot: generate (or take from cache), play once, exit
.\venv\Scripts\python.exe -m procedural_animation.procedural_conductor --prompt "A person waves both arms /s 25"
# offline
.\venv\Scripts\python.exe -m procedural_animation.procedural_conductor --bvh assets\kimodo\clips\kimodo-gen\wave.bvh --loop
.\venv\Scripts\python.exe -m procedural_animation.procedural_conductor --clip remote_kimodo_service\cache\<file>.npz --loop
```

| Flag | Default | |
|---|---|---|
| `--prompt` / `--bvh` / `--clip` | none = REPL | the source; mutually exclusive |
| `--seconds` | 9 | clip length, max 10 (Kimodo's limit per prompt) |
| `--steps` | 33 | denoising steps (100 until 2026-10-09; the Spark's default follows) |
| `--seed` | 0 | an integer or `random` |
| `--spark-url` | `http://127.0.0.1:9000` (env `KIMODO_URL`) | the tunnel's end |
| `--timeout` | 60 s (env `KIMODO_TIMEOUT`) | per request |
| `--cache-dir` | `remote_kimodo_service\cache` (env `KIMODO_CACHE_DIR`) | gitignored |
| `--loop` | off | one-shot / offline: loop until `Ctrl+C` (the REPL always loops) |
| `--rate`, `--speed` | 60 Hz, 1.0 | send rate, playback speed |
| `--pose-ip/--pose-port`, `--face-ip/--face-port` | 127.0.0.1:9001, :11111 | conductor.py's defaults |
| `--no-face`, `--dry-run` | | skip the head channel; send nothing at all |

Exit codes for one-shot: 0 played, 2 error (bad prompt, refused clip), 3 Spark
unreachable and the clip not cached.

### 9.3 Stage 1 — the prompt (Windows, main thread)

A REPL line that starts with `/` is a command:

| Command | |
|---|---|
| `/list` | the cached clips, numbered |
| `/play N` | queue cached clip N (works offline) |
| `/next` | cut to the queued clip now instead of at the end of the current pass |
| `/status` | what is playing (pass number), how many clips are queued / generating |
| `/health` | ask the Spark service |
| `/help`, `/quit` | (`Ctrl+C` also quits) |

Anything else is a prompt. Options can sit anywhere in it, also in `--prompt`:
`/s N` steps, `/seed N` or `/seed random`, `/t N` seconds. `A person walks /s 25 /t 4`
asks for 4 s at 25 steps. Only standalone `/word` tokens count as options, so
"and/or" stays in the prompt; an unknown option is refused with a one-line message.

`parse_prompt` turns the line into a `GenerationRequest` (`kimodo_contract.py`):
the prompt with whitespace collapsed, the seed (`random` is drawn **here**, on the
laptop, so the request and its cache key are known before anything is sent), the
frame count `round(seconds × 30)`, the steps and the model name
(`Kimodo-SOMA-RP-v1.1`). The seed defaults to a fixed 0, so typing the same prompt
again is an instant cache hit; `/seed random` gives variation.

The request goes onto a FIFO queue and the prompt returns immediately: typing never
waits for generation.

### 9.4 Stage 2 — cache first (Windows, "generation" thread)

One background thread works through the queue, **one request at a time**. (The
service only generates one clip at a time anyway; several requests in flight would
just wait at its lock and time out there.)

The cache key is the SHA-256 of a canonical JSON of contract version, model, prompt,
seed, frame count and steps. The same function computes it on both sides of the
network. Files are named readably,
`<prompt-slug>__s<seed>__<frames>f__<steps>st__<first 12 hex of the key>.npz`, and
are found by the key suffix. A hit is unpacked, validated and retargeted without
touching the network at all.

### 9.5 Stage 3 — the request (`kimodo_client.py`)

On a miss: `POST /generate` with `{prompt, seed, num_frames, steps, model}` as JSON,
stdlib `urllib` only (the Windows venv has no HTTP library and needs none). The
request is synchronous with a 60 s timeout; nothing else waits on it.

Every failure leaves the client as one of two exceptions with a one-line message,
never a traceback:

| What happened | How it shows up | Message |
|---|---|---|
| Tunnel not running | connection refused (on Windows only after 2.05 s: the OS retries the SYN, measured) | `connection refused ... is the SSH tunnel running?` |
| Tunnel up, service not running or still loading | ssh accepts locally, then closes: `RemoteDisconnected` / reset, **not** refused | `accepted and closed the connection - tunnel up, service not running?` |
| No answer in time | socket timeout | `no answer from ... within 60 s` |
| Transfer broke off | incomplete read / reset mid-body | `transfer ... broke off` |
| Service said no | HTTP 4xx/5xx, with the service's `detail` | `service answered 500: generation failed: ...` |

In the REPL, a failure prints that line, playback continues untouched, and cached
clips stay available (`/list`, `/play N`).

### 9.6 Stage 4 — generation (`kimodo_service.py`, on the Spark)

- **Startup:** `HF_HOME` is set to `/opt/huggingface_cache` (the shared cache that
  already holds the Kimodo weights and the LLM2Vec / Llama-3-8B text encoder) before
  Kimodo is imported; then `load_model("Kimodo-SOMA-RP-v1.1", device="cuda")` once,
  inside FastAPI's lifespan hook, so the port only accepts requests once the model is
  warm. It refuses to bind `0.0.0.0`: only `127.0.0.1` (default, for the tunnel) or
  the Tailscale IP.
- **Validation** (pydantic): prompt 1–1000 characters, `num_frames` 1–300 (10 s),
  steps 1–1000. A different `model` than the one loaded → 409. `first_frame` (the
  chaining constraint, reserved in the schema) → 501 in v1. A missing seed is drawn
  by the service and returned in `X-Seed`.
- **The lock:** an `asyncio.Lock` serialises generations, so a running generation is
  never interrupted or overlapped; a second request waits, and that wait is measured.
- **Server-side result cache:** the last 32 clips stay in memory under the same key.
  If the client timed out while the GPU kept working (a thread cannot be cancelled),
  the retry of the same request gets the finished clip instead of a second
  generation.
- **Generation** runs in a worker thread: Python, NumPy, torch and CUDA are seeded
  with the request's seed, then
  `model(prompts=[prompt], num_frames=…, num_denoising_steps=…, post_processing=True)`
  under `torch.no_grad()`. `post_processing=True` stays on: it is Kimodo's foot-skate
  cleanup and constraint enforcement. CUDA is synchronised before the clock stops, so
  the time logged is the real GPU time.
- **What Kimodo returns** (read from its installed source and checked on real
  output): it predicts on its 30-joint `somaskel30`, post-processes the local
  rotations, then converts to the 77-joint `somaskel77` in one forward-kinematics pass
  (`output_to_SOMASkeleton77`). The fingers come from a fixed relaxed-hands rest pose
  (Kimodo does not animate hands). `global_rot_mats` and `posed_joints` therefore
  come from the same FK, in Kimodo's **standard T-pose** convention (identity = the
  T-pose); `root_positions` is `posed_joints[:, root]`, the Hips; `foot_contacts` are
  booleans, 6 per frame (the docs say 4). Kimodo's frame: right-handed, Y up, +Z
  forward, metres, 30 fps.
- **Packing:** the arrays are written with `kimodo_contract.pack` (below), unpacked
  once more as a self-test so the service never sends what the client would refuse,
  and returned as `application/octet-stream` with headers `X-Generation-Seconds`,
  `X-Queue-Seconds`, `X-Seed` and `X-Cache` (hit/miss). One line per request goes to
  the console and to `timing_log.txt`.

### 9.7 Stage 5 — the NPZ contract (`kimodo_contract.py`)

numpy-only and with no package imports, so the **same file** is imported on the Spark
and on Windows. One clip of T frames:

| Key | Shape, dtype | |
|---|---|---|
| `global_rot_mats` | (T, 77, 3, 3) float32 | global joint rotations, Kimodo's frame, standard T-pose convention |
| `root_positions` | (T, 3) float32 | metres |
| `posed_joints` | (T, 77, 3) float32 | metres; global joint positions, used to prove the rotations' meaning |
| `foot_contacts` | (T, N) float32 | 0/1; N = 6 from Kimodo 1.0.0 |
| `fps` | () float32 | 30 |
| `bone_order_names` | (77,) unicode | Kimodo's joint order = the BVH joints after `Root` |
| `meta_json` | () unicode | prompt, seed, num_frames, steps, model, generation time, Kimodo version, created, contract version |

`np.savez_compressed`, about 890 KB for 9 s. Loaded with `allow_pickle=False`, so
nothing in a file can execute code. `unpack` checks structure only: every key
present, shapes, 77 names, finite values, positive fps, valid JSON, matching contract
version. Anything else raises `ContractError`.

### 9.8 Stage 6 — the adapter and the self-check (`kimodo_adapter.py`)

The retarget was built and tested against Kimodo's own T-pose **BVH**
(`assets/kimodo/soma_skeleton/somaskel77_standard_tpose.bvh`, read by
`source_skeletons.load_soma77`). The adapter bridges the three differences between
that skeleton and the NPZ:

1. **The `Root` wrapper.** The BVH has 78 joints, `Root` first; Kimodo's 77 are the
   rest, in the same order (checked name by name). `Root` gets an identity rotation.
2. **Units.** The NPZ is in metres, the BVH skeleton in centimetres, so positions are
   multiplied by 100. Both the rest offsets and the frames have to be in the same
   unit; the retarget's root scaling (9.9) cancels a factor applied to both, but not
   one applied to only one of them.
3. **The root.** The Hips joint's own position (`posed_joints[:, Hips]`), the same
   quantity the BVH path uses.

Then the **self-check**: forward kinematics over the BVH's standard T-pose bone
offsets, with the received rotations, starting from the received Hips position, must
land on Kimodo's own `posed_joints` within 0.5 cm. If it doesn't, the rotations are
tried as Kimodo's *native* rest convention (the one `save_motion_bvh(...,
standard_tpose=False)` writes; converted with Kimodo's own per-joint offset table,
`G_std = G_native · Oⱼᵀ`). If neither fits, the clip is refused with both errors
in the message, and is **never cached**. This one check catches a transposed
rotation, a unit slip, a reordered skeleton or a convention change in a future Kimodo
version. On real output it misses by 0.00003 cm (float32 rounding), and
`root_positions` equals the Hips exactly.

### 9.9 Stage 7 — the retarget (`procedural_animation/retarget.py`)

The same technique as `pose_solver`, applied to a source skeleton instead of
landmarks: global orientations in Unreal component space against **Manny's measured
rest pose**, then parent-local rotations over Manny's full chain. No local rotation
is ever copied across rigs, and no quaternion component is ever swapped or negated.

**Change of basis.** Kimodo: +X = the character's left, Y up, +Z forward. Manny's
component space: +X = the character's left, +Y forward, Z up. So
`C = [[1,0,0],[0,0,1],[0,1,0]]`, i.e. (x, y, z) → (x, z, y). It is a reflection
(det −1) and its own inverse, and rotations change basis as `C · R · C`; never
`C · Rᵀ · C` (that is the inverse rotation, the bug of an earlier attempt).

**The mapping**, per source skeleton (`source_skeletons.SOMA77_TO_MANNY`), all 60
streamed bones:

| Manny | SOMA joint | Note |
|---|---|---|
| `pelvis`, `spine_01`, `spine_02`, `spine_04` | `Hips`, `Spine1`, `Spine2`, `Chest` | |
| `neck_01`, `head` | `Neck1`, `Head` | SOMA's `Neck2` bend lands on these two |
| `clavicle/upperarm/lowerarm/hand_l` | `LeftShoulder/LeftArm/LeftForeArm/LeftHand` | and `_r` |
| `thigh/calf/foot/ball_l` | `LeftLeg/LeftShin/LeftFoot/LeftToeBase` | **SOMA's `LeftLeg` is the thigh** |
| `<finger>_metacarpal, _01.._03` | `<Finger>1..4` | SOMA's `<Finger>1` is the metacarpal |
| `thumb_01..03` | `Thumb1..3` | both rigs' first thumb bone is the metacarpal |

`spine_03`, `spine_05` and `neck_02` are not streamed, so Unreal holds them at bind
relative to their parent; the retarget models them exactly the same way, or every
child's local rotation would be computed against a parent Unreal doesn't have.

**The alignment, once at start-up.** For each Manny bone `b` driven by source joint
`j`, `A[b]` re-poses Manny's bind orientation into the source's rest pose (A-pose →
T-pose) with the minimal swing that turns Manny's rest bone direction onto the source
bone's rest direction:

```
A[b]       = swing(manny_rest_dir[b] → C · src_rest_dir[j]) · manny_rest_global[b]
G_manny[b] = (C · G_src[j](t) · C) · G_ue_rest[j]⁻¹ · A[b]       per frame
local[b]   = G_manny[parent(b)]⁻¹ · G_manny[b]                    over Manny's full chain
```

For SOMA in the standard convention the source rest globals are identity, so
`G_ue_rest` drops out. Manny's rest directions come from `pose_solver`'s own FK of
the verified rig dump (a child joint where one exists, otherwise the bone's own +X
axis, −X on the right side). `hand_*` aims at `middle_01` like SOMA's
`Hand → Middle2`. The **head** is the one exception (`FULL_FRAME_BONES`): both rest
heads look straight ahead, so the alignment is the identity map of rest frames
rather than a swing. Swinging Manny's head axis onto SOMA's `Head → HeadEnd`, which
leans back 6.5° in SOMA's skull geometry, tilted every head up by that much
(measured).

Bone directions come out exact by construction: every Manny bone points where the
source bone points, in absolute component-space terms.

**The pelvis position.** The source root (cm) goes through `C`, is scaled by Manny's
rest pelvis height over SOMA's (95.90 / 100.0 = 0.959, so stride length matches
Manny's legs), and is anchored so the source's rest lands exactly on Manny's rest
pelvis (0, 2.28, 95.90) cm. A source walking 100 cm forward moves Manny 95.9 cm along
+Y. This is real root motion, which the webcam lane cannot give.

**The head for the MetaHuman.** `head_rotation = G_manny[head] · manny_rest_global[head]⁻¹`,
the same quantity `PoseSolver.head_rotation` holds in the webcam lane, so it goes
through `head_rotation_to_curves()` unchanged (§2, wire formats).

The result is a `RetargetedMotion`: per frame 60 parent-local quaternions in wire
order (22 body, 19 left hand, 19 right hand), the pelvis position and the head
rotation. A 9 s clip is self-checked and retargeted in ~0.06 s, on the generation thread. The clip is
written to the cache only now, after it has passed all of the above, and handed to
the player's queue.

### 9.10 Stage 8 — playback (`remote_kimodo_service/player.py`)

`LoopPlayer` runs on its own thread and does nothing but keep time and send:

- **Clock:** every 1/60 s (`time.perf_counter` + sleep to the next tick). If it ever
  falls behind it resets instead of sending a catch-up burst. Worst lateness is
  measured and printed on exit: 0.0 ms so far, including while clips were being
  retargeted on the other thread.
- **Sampling:** `RetargetedMotion.sample(t)` slerps every bone's local rotation
  between the two neighbouring 30 fps source frames, lerps the pelvis and slerps the
  head, so 30 fps clips play smoothly at 60 Hz. `--speed` scales `t`.
- **Queue:** the current clip **loops**. A clip that arrives waits until the current pass
  ends and then takes over; since 2026-12-14 a chained clip continues the last frame
  (slerped hand-over, no held frame), and *Interrupt* splices one in mid-clip (`/next` and
  `--plain` still cut at once). Clips play exactly as retargeted: no re-centring, no heading alignment,
  no crossfade, no idle loop, so a new clip may start elsewhere and facing elsewhere.
  Those layers come next (§10). Before the first clip arrives nothing is sent.
  One-shot mode plays its clip once (or loops with `--loop`) and exits.
- **Sending** (`Sender`, the same encoders `conductor.py` uses, imported read-only):
  - **Pose → OSC `/kai/pose/Kai_ProceduralGen`, UDP 9001** (face: subject
    `Kai_ProceduralGen_Face`): `present = 1.0`, then for each of
    the 60 bones position x/y/z + rotation x/y/z/w = **421 floats**, always. The pelvis
    carries the retargeted root position; every other body bone its bind offset
    (`pose_solver.BIND_POSITIONS`), every finger its rig offset (`FINGER_CHAIN`).
  - **Head → Live Link Face, UDP 11111:** a 61-channel packet with all blendshapes
    at 0 (Kimodo has no face) and `headYaw/Pitch/Roll` from
    `head_rotation_to_curves(head_rotation)`.
  - **On stop:** the last pose sent once more with `present = 0.0` - the "tracking
    lost" signal `conductor.py` sends while running when it loses the performer.
    (Conductor itself sends nothing when it is stopped; the GUI sends that packet for
    it on camera Stop.)
  - **Muted** (`sending = False`, the GUI's Stop sending): the clock and queue run on;
    the first muted tick sends that same present=0 packet (`hold_last`), then nothing.
- **Queue editing (GUI):** `clear_pending()` takes the queued clips back out in order;
  the GUI removes or reorders and enqueues the rest again. The CLI never calls it.

### 9.11 Stage 9 — Unreal

Nothing in Unreal knows the motion is generated. The `MediaPipeLiveLink` plugin
receives the same packet as from the webcam lane and drives Manny (§5); the IK
Retargeter carries Manny onto the MetaHuman body (§6); the Live Link Face packet
drives the MetaHuman's visible head through `ABP_Face` exactly as for the webcam
(§6, "Who owns the head"). No plugin, AnimBP or MetaHuman asset was changed.

### 9.12 Measured

On the GB10 (`kaspar`), 2026-10-07, a 9 s clip (270 frames), through the SSH tunnel
over a direct Tailscale connection:

| Steps | Generation | Transfer (~890 KB) |
|---|---|---|
| 100 (default until 2026-10-09) | 5.8 s warm (7.3 s on the first request after start) | 0.3–1.3 s |
| 50 | 2.9 s | |
| 33 (default now) | 2.0–2.1 s (read from the GUI, 2026-10-13) | 0.8–1.6 s |
| 25 | 1.5 s | |
| 10 | 0.7 s | |

Each REPL line prints the split (`generating + queued + transfer`), so a slow day
shows whether the GPU or the link is at fault. `/health` round trip: 76 ms. Cache
hit: no network, ~0.07 s to unpack, self-check and retarget (measured on a 9 s clip). Accuracy on real Kimodo output: FK
self-check 0.00003 cm; 40 Manny bone directions within 0.0006° of Kimodo's own joint
positions; the face-channel head decodes to the body's head exactly.

### 9.13 Tests

```powershell
.\venv\Scripts\python.exe procedural_animation\tests\procedural_checks.py
```

No GPU, no Spark, no engine; 56 checks, exit code 1 on any failure. As in
`solver_checks.py`, ground truth is independent of the retarget's own tables
(anatomical joint correspondence, an Unreal-style FK written in the test).

| # | What |
|---|---|
| 1 | Rest identity: SOMA's T-pose in → every Manny bone points along the source, pelvis on Manny's rest pelvis, neutral head |
| 2 | Direction truth on all 243 Kimodo BVH clips (both conventions), every frame |
| 3 | Change of basis: walk +Z → Manny +Y; a left turn faces +X (an inverted rotation would face −X); left arm raise lifts `upperarm_l` only |
| 4 | Head channel: the Live Link Face curves decode to the sent body's head, every frame |
| 5 | Wire format: the player's `/kai/pose/Kai_ProceduralGen` and face subject `Kai_ProceduralGen_Face`, 421 floats, conductor.py's bone order |
| 5b | Player, real time: loops, hand-over at the end of a pass, 421-float packets, present 1 → 0 on stop, ~60 Hz; `clear_pending()` returns the queue in order while the current clip keeps playing |
| 6 | Client resilience against stub servers: refused, accept-and-close, timeout, HTTP 500, malformed NPZ; nothing cached, the player keeps sending; a cache hit never touches the network; prompt options; `fetch_detailed()` reports timings + cache file on a miss, the same NPZ meta and no request on a hit |
| 7 | NPZ contract: NPZ path == BVH path (both conventions), exact keys/shapes/dtypes, metres; transposed, cm, reordered, NaN, missing key, truncated → refused; a **real Kimodo clip** (`tests/fixtures/kimodo_real_turn_around_2s.npz`) passes the self-check and direction truth |

`remote_kimodo_service/fake_kimodo_server.py` is a stdlib stand-in for the service
(clips built from the BVH library, plus failure modes); the tests use it, and it can
replace the Spark for offline REPL or GUI work:
`.\venv\Scripts\python.exe -m remote_kimodo_service.fake_kimodo_server --delay 3`.

The GUI's two lanes have their own offline checks (52, from the module root):
`.\venv\Scripts\python.exe tests\gui_checks.py` - both lanes sending side by side; the
mute on each lane (the real Conductor send path over real UDP, and the real player):
one held present=0 frame, then silence, Resume, the held frame on stop; a generation in
flight across Stop playback lands in the cache unplayed; queue editing and player
restart; the generation-time text; the Sequencer (play order, background generation
order, auto-continue / Continue, a next block not ready, end of sequence, the Queue
taking over, JSON).

### 9.14 Known limits

- **Head yaw beyond 75°.** The face-channel head curves are absolute; Unreal was only
  measured linear to 75°, and generated motion turns the whole body (7 of 243 library
  clips reach ±180°, where the Euler yaw also wraps). Open problem, §10. Seen on
  2026-10-13, by eye: a head at ~85° and a full turn through ±180° looked right, with
  no flip at the wrap.
- **Head pitch is Kimodo's.** The face channel reproduces Kimodo's head pitch within
  0.1–0.5° (measured 2026-10-13, §10), so a raised or bowed head on the MetaHuman is in the
  generated motion: some prompts and seeds stand with the head 20–25° up. Judge heads
  from eye height; a camera at chest height looks up under the chin.
- **Transitions:** chained clips are seamless (2026-12-14); library clips, Next and stay in
  place still cut; no re-centring (§9.10).
- **Hands** are Kimodo's static relaxed pose; **no face** animation (neutral
  blendshapes); max **10 s** per prompt; 30 fps source.
- **The Spark is shared** (another user is logged in): a busy GPU shows up as
  generation time, and a queued request as `queued` time.

## 10. Open items / next steps

Generated-motion lane:

- **Head yaw beyond 75° on the face channel.** The Live Link Face head curves are
  absolute component-space rotation, measured linear only up to 75°. Generated
  motion turns the whole body: of 243 library clips, 13 exceed 75° of head yaw and
  7 reach ±180°, where the Euler yaw also wraps (`headYaw` jumps from +3.6 to −3.6 in
  one frame). What the MetaHuman does there is unmeasured, and the offline head test
  decodes with the same linear model, so it passes regardless. Next: a
  `tests/ue_head_probe.py` stage at 90/135/180°, then decide (cap the yaw, keep the
  heading near the camera, or rely on Unreal if it stays linear). The 2026-10-13 run
  points to linear: ~85° and a full ±180° turn looked right, by eye.
- **Head and neck on the MetaHuman (run of 2026-10-13, `261013_Kai_Kimodo_v2.mp4`).**
  By eye: chin up while standing, the face upright while the torso hunched, the head
  looking back in a turn, a fold in the collar. Measured offline on the cached clips that
  played (real adapter, retarget and `head_rotation_to_curves`; Kimodo's head pitch taken
  independently, from the elevation of Head → mid-eyes in `posed_joints` against the
  T-pose BVH):

  | Clip, moment | Sent head pitch | Kimodo's head | Torso lean |
  |---|---|---|---|
  | three jumping jacks, standing | +19…+26° | +19…+26° | +4…+7° |
  | high fiving, standing | +8° | +8° | −3° |
  | break dancing, hunched | −13° | −13° | +14° |
  | sprints 100m, facing the camera | +14° | +13° | +3° |

  Sent minus Kimodo is 0.1–0.5° while the body faces the camera (larger near 180° of
  yaw only because an Euler pitch is not a character-relative pitch there). The T-pose
  reference is level enough: quiet standing frames over 133 clips give a median of +5.5°
  per clip. The turn is a look back over the shoulder in Kimodo's data (head −80° against
  the chest). The Unreal camera stood at about chest height (the horizon crosses the
  character's chest), which shows a level head from under the chin. So the retarget and
  the face channel are exact; the look is Kimodo's motion plus the camera; the collar
  fold is the neck seam listed under the live lane below. **Update 2026-10-15:** that
  run had the actor on Use Live Link, which gives the MetaHuman Manny's neck and
  shoulder lengths (§6.3) - very likely the collar fold. Judge it again on the §6.1
  setup before D below.

  Proposed, none implemented (awaiting Malte):
  - **A. No change to the retarget or the face channel.** Add the measurement as a check
    in `procedural_checks.py`: on the real fixture, the sent head pitch equals Kimodo's
    position-derived pitch (frames facing the camera), so a future change that tilts
    the head is caught by something independent of the retarget's own tables.
  - **B. Judge heads from eye height** (no code): the Unreal camera at the MetaHuman's eye
    height before calling a head wrong.
  - **C. Optional head-pitch limit layer** in the player, off by default like "stay in
    place": a soft limit on the head's pitch relative to the torso (e.g. ±15°), applied
    alike to the body stream's `neck_01`/`head` and to the face channel's
    `head_rotation`, so the two can never disagree. Only if B still shows heads that are
    unwanted; steering by prompt or seed is the alternative that leaves the motion alone.
  - **D. Measure the neck seam before deciding:** a `ue_head_probe.py` stage that replays
    a generated clip and reads the Body and Face `neck_01`/`neck_02`/`head` back. The
    known remedy (the `ABP_Face` layered-blend root moved to `FACIAL_C_FacialRoot`) is
    the Epic-asset edit decided against (CLAUDE.md), so it waits for the numbers.
- **Playback layers deferred from v1:** re-centring each clip on where the last one
  ended, with heading alignment (the face channel's head rotation must be turned by
  the same yaw, or head and body disagree); a per-bone slerp crossfade (~0.3 s); an
  idle loop; a stage box.
- **The GUI's Prompt tab, for real:** run with the real Spark and Unreal on 2026-10-13
  (fresh and cached clips, queue, library, loop, stay in place). Still open, with the
  camera: both lanes at once, Stop/Resume sending, and what Manny and the MetaHuman do
  on a held present=0 frame.
- **Chaining: built 2026-12-14** (contract v2 `history`/`closing`, replacing the reserved
  `first_frame`): to be run against the Spark and in Unreal.
- **Later phases:** ARDY-Core streaming (prompt changes mid-motion), a mixer with the
  webcam lane ("AI body, webcam face and hands"), ARDY-SOMA when released.

Live lane:

- **Head is still a bit wobbly live.** The conversion itself is exact (§8), so
  the jitter comes from the face-mesh basis frame to frame and/or smoothing;
  measure it on a recording before tuning anything.
- **Ear/nose fallback head aim - now load-bearing.** Head rotation depends
  entirely on the face mesh, which is lost when the performer turns away. Blend
  to an aim from the pose model's `LEFT_EAR`/`RIGHT_EAR`/`NOSE` as face
  confidence drops, reusing the occlusion-gating hysteresis. Record a 360° turn
  first so the dropout point is measured.
- **Lean calibration with a turned torso.** `measure_torso_lean_deg()` reads
  lean along the camera's forward axis, so calibrating while turned
  under-counts Manny's 5.8° rest lean (0.35° at 20°, 1.7° at 45°). Calibrate
  square to the camera until this is fixed.
- **MetaHuman-side effects of the head curves** (measured, not ours, before
  2026-10-15 on the Use Live Link setup - re-measure on §6.1): the
  Body mesh's `neck_01` also reacts to them (up to 13° for a 50° pitch) while
  the Face mesh's `neck_01` barely moves (~2°), a possible seam at the neck;
  and the pelvis/spine shift by up to 1.6°.
- **Make the editor viewport work without Play**: set *Update Animation in Editor*
  in `BP_NewMetaHumanCharacter`'s construction script (§6.2).
- **Root translation: v1 built 2026-10-15** (`pose_solver.py`, "root translation";
  `cv2.solvePnP` of the world against the image landmarks). Open: glide back to the
  centre when the hips are lost, jump mode, the real focal length (`TODO.md` §8).
- **Distortion layer** - tracking artefacts as art-directable effects,
  downstream of a clean solver (see CLAUDE.md for the plan).
- **Face crop experiment** - reinstate `head_pose_capture.py` on a crop around
  the pose-derived head, only if the landmark-derived basis proves fragile.
- **Knees converge** - the character's stance is narrower than the
  performer's (~0.65 knee/hip ratio). Not investigated.
- **Finger twist**: unconstrained, same limitation as body twist - MediaPipe
  gives joint positions, not rotations, so finger roll can't be observed.
  (Wrist roll can, from the palm plane - §8.)
- **Cleanup** (done 2026-10-09): unused files and the old Kimodo pipelines are in
  `_old\` (`_old\README.md`); `mediapipe_pose_osc_protocol.py` followed on 2026-10-16.
- Benchmark Full Body IK vs. Body Mover + Limb IK Solvers for the MetaHuman
  retarget (§6).
