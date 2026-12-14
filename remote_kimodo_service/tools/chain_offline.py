"""Milestone 2 check, on the Spark: chain prompts through history constraints and measure
the seams. No HTTP, no Windows: the model is driven through the SAME code the service
uses (kimodo_service.Generator.generate -> kimodo_chaining -> contract.pack), so what
passes here is what the service sends.

Run it in your SSH session, from remote_kimodo_service/, with the service STOPPED (it loads
its own copy of the model):

    venv/bin/python tools/chain_offline.py
    venv/bin/python tools/chain_offline.py --seconds 4 --history 8 --steps 33 --loop --self-loop
    venv/bin/python tools/chain_offline.py --prompts "A person walks forward" "A person waves both arms"

What it does:
  chained    the prompts one after another; every segment after the first continues the
             last N frames of the one before (history constraints)
  baseline   the same prompts generated independently, simply placed one after another -
             the seams this work removes (expect jumps)
  --loop     the last chained segment also ends on the first segment's first N frames, and
             the wrap (last -> first) is measured as one more seam
  --self-loop one extra segment that continues the chain AND ends on its own start window:
             played twice in a row, its wrap is measured too (auto-continue off)

Writes to chain_out/<date-time>/ (gitignored; delete it when done):
  chained.npz / baseline.npz   the stitched timelines as contract-v2 clips: copy them to the
                               laptop and play them with
                               procedural_conductor --clip chained.npz --loop
  chained.bvh / baseline.bvh   via Kimodo's own exporter, if its BVH dependencies are installed
  segments/*.npz               every segment as the service would have sent it
  report.txt                   the seam table and each segment's history / closing error
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent           # remote_kimodo_service/
sys.path.insert(0, str(HERE))
import kimodo_contract as contract  # noqa: E402
import seam_metrics  # noqa: E402

DEFAULT_PROMPTS = [
    "A person walks forward slowly",
    "A person stops and waves with the right hand",
    "A person turns around to the left",
    "A person crouches down and stands back up",
]


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS)
    ap.add_argument("--seconds", type=float, default=4.0, help="new motion per segment")
    ap.add_argument("--history", type=int, default=contract.DEFAULT_HISTORY_FRAMES,
                    help=f"history frames N (1..{contract.MAX_HISTORY_FRAMES})")
    ap.add_argument("--steps", type=int, default=contract.DEFAULT_STEPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loop", action="store_true", help="close the chain onto its first segment")
    ap.add_argument("--self-loop", action="store_true", help="add one segment that loops onto itself")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--model", default=contract.DEFAULT_MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--hf-home", default=os.environ.get("HF_HOME", "/opt/huggingface_cache"))
    ap.add_argument("--out", type=Path, default=HERE / "chain_out" / datetime.now().strftime("%Y%m%d-%H%M%S"))
    return ap.parse_args(argv)


def stitch(parts: list[contract.KimodoClip], label: str) -> tuple[contract.KimodoClip, list[int]]:
    """One timeline from segments laid end to end, and the first frame of each but the first."""
    seams, n = [], 0
    for p in parts[:-1]:
        n += p.num_frames
        seams.append(n)
    cat = {k: np.concatenate([getattr(p, k) for p in parts]) for k in
           ("global_rot_mats", "root_positions", "posed_joints", "foot_contacts", "smooth_root_pos")}
    clip = contract.KimodoClip(fps=parts[0].fps, bone_order_names=parts[0].bone_order_names,
                               meta={"prompt": label, "seams": seams,
                                     "segments": [p.meta.get("prompt") for p in parts]}, **cat)
    return clip, seams


def cut(clip: contract.KimodoClip, start: int) -> contract.KimodoClip:
    """Frames start.. of a clip (block 1 after a loop wrap is played from frame N)."""
    keys = ("global_rot_mats", "root_positions", "posed_joints", "foot_contacts", "smooth_root_pos")
    return contract.KimodoClip(fps=clip.fps, bone_order_names=clip.bone_order_names, meta=dict(clip.meta),
                               **{k: getattr(clip, k)[start:] for k in keys})


def report_seams(title: str, clip: contract.KimodoClip, seams: list[int], out: list[str]) -> int:
    names = clip.bone_order_names
    stats = seam_metrics.seam_stats(clip.posed_joints, clip.root_positions, seams,
                                    names.index("RightLeg"), names.index("LeftLeg"))
    out.append(f"\n{title}: {len(seams)} seams")
    out += ["  " + s.line() for s in stats]
    flagged = sum(s.flagged for s in stats)
    out.append(f"  -> {flagged} of {len(stats)} flagged (ratio > {seam_metrics.RATIO_WARN:g} "
               f"or a jump > {seam_metrics.JUMP_WARN_CM:g} cm)")
    return flagged


def save_bvh(model, clip: contract.KimodoClip, path: Path, out: list[str]) -> None:
    try:
        import torch
        from kimodo.exports.bvh import save_motion_bvh
        skel = model.output_skeleton
        local = skel.global_rots_to_local_rots(torch.from_numpy(clip.global_rot_mats.astype(np.float32)))
        save_motion_bvh(path, local, torch.from_numpy(clip.root_positions.astype(np.float32)),
                        skeleton=skel, fps=clip.fps)
        out.append(f"wrote {path}")
    except Exception as e:  # noqa: BLE001 - the NPZ is the result; BVH is a convenience
        out.append(f"(no BVH for {path.name}: {type(e).__name__}: {e})")


def main(argv=None) -> int:
    args = parse_args(argv)
    os.environ["HF_HOME"] = args.hf_home
    import kimodo_service   # the service's own Generator: the same code path as /generate

    n_new = max(1, round(args.seconds * contract.KIMODO_FPS))
    N = args.history
    prompts = [contract.GenerationRequest.normalize_prompt(p) for p in args.prompts]
    out_dir = args.out
    (out_dir / "segments").mkdir(parents=True, exist_ok=True)
    lines: list[str] = [f"chain_offline {datetime.now():%Y-%m-%d %H:%M:%S}: {len(prompts)} prompts, "
                        f"{n_new} new frames each, history {N}, {args.steps} steps, seed {args.seed}"]

    gen = kimodo_service.Generator(args.model, args.device)
    gen.load()
    if float(gen.model.fps) != contract.KIMODO_FPS:
        lines.append(f"WARNING: model.fps is {gen.model.fps}, the contract assumes {contract.KIMODO_FPS}")

    def run(req: contract.GenerationRequest, tag: str) -> contract.KimodoClip:
        t0 = time.perf_counter()
        data, gen_s = gen.generate(req)
        clip = contract.unpack(data)
        (out_dir / "segments" / f"{tag}.npz").write_bytes(data)
        m = clip.meta
        bits = [f"{tag:12s} {clip.num_frames:3d} frames  {gen_s:5.2f} s"]
        if m.get("text_encoding_s") is not None:
            bits.append(f"text {m['text_encoding_s']:.2f} s")
        if m.get("history_error_cm") is not None:
            bits.append(f"history err {m['history_error_cm']:.3f} cm, heading {m.get('heading_deg')} deg")
        if m.get("closing_error_cm") is not None:
            bits.append(f"closing err {m['closing_error_cm']:.3f} cm")
        if m.get("window_fk_body_cm") is not None:
            bits.append(f"window FK body {m['window_fk_body_cm']:.3f} cm, "
                        f"fingertips {m['window_fk_hand_end_cm']:.2f} cm")
        bits.append(repr(req.prompt))
        lines.append("  " + "  ".join(bits))
        print(lines[-1], f"({time.perf_counter() - t0:.1f} s wall)")
        return clip

    lines.append("\nsegments:")
    chained: list[contract.KimodoClip] = []
    for i, p in enumerate(prompts):
        req = contract.GenerationRequest.build(p, args.seed, seconds=n_new / contract.KIMODO_FPS, steps=args.steps,
                                               model=args.model)
        history = contract.MotionWindow.tail(chained[-1], N) if chained else None
        closing = contract.MotionWindow.head(chained[0], N) if (args.loop and i == len(prompts) - 1 and chained) else None
        chained.append(run(req.chained(history, closing), f"chain{i + 1}"))

    flagged = 0
    parts = list(chained)
    if args.loop and len(chained) > 1:
        parts.append(cut(chained[0], N))   # the wrap: block 1 again, from frame N
    clip, seams = stitch(parts, "chained: " + " | ".join(prompts))
    flagged += report_seams("chained" + (" (+ the loop wrap)" if args.loop else ""), clip, seams, lines)
    (out_dir / "chained.npz").write_bytes(contract.pack(clip))
    save_bvh(gen.model, clip, out_dir / "chained.bvh", lines)

    if args.self_loop:
        req = contract.GenerationRequest.build(prompts[0], args.seed, seconds=n_new / contract.KIMODO_FPS,
                                               steps=args.steps, model=args.model)
        home = contract.MotionWindow.tail(chained[-1], N)
        looped = run(req.chained(home, home), "selfloop")
        clip2, seams2 = stitch([chained[-1], looped, looped, looped], "self-loop x3")
        flagged += report_seams("self-loop (entry + 2 wraps)", clip2, seams2, lines)
        (out_dir / "selfloop.npz").write_bytes(contract.pack(clip2))

    if not args.no_baseline:
        base = []
        for i, p in enumerate(prompts):
            req = contract.GenerationRequest.build(p, args.seed, seconds=n_new / contract.KIMODO_FPS,
                                                   steps=args.steps, model=args.model)
            base.append(chained[0] if i == 0 else run(req, f"plain{i + 1}"))   # chain1 IS the plain request
        bclip, bseams = stitch(base, "baseline: " + " | ".join(prompts))
        report_seams("baseline (independent, laid end to end - jumps expected)", bclip, bseams, lines)
        (out_dir / "baseline.npz").write_bytes(contract.pack(bclip))
        save_bvh(gen.model, bclip, out_dir / "baseline.bvh", lines)

    lines.append(f"\n{'NO SEAM FLAGGED' if not flagged else f'{flagged} SEAM(S) FLAGGED'} in the chained runs. "
                 f"Output: {out_dir}")
    text = "\n".join(lines)
    (out_dir / "report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
