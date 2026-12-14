"""Kimodo generation service. Runs on the DGX Spark, started by hand in your SSH session:

    python kimodo_service.py                        # 127.0.0.1:9000, through the SSH tunnel
    python kimodo_service.py --host 100.83.6.8      # on the Tailscale IP, no tunnel needed

It ends when you log out, on purpose (CLAUDE.md, "Service lifetime"). No tmux/screen/
nohup/systemd, no auto-restart.

    POST /generate   {"prompt", "seed", "num_frames", "steps", "model", "history"?, "closing"?}
                     -> the clip as NPZ bytes (kimodo_contract.py), headers
                        X-Generation-Seconds, X-Queue-Seconds, X-Seed, X-Cache
                     history / closing (contract v2, base64 motion windows): the clip
                     continues the history seamlessly and/or ends on the closing frames
                     (kimodo_chaining.py; docs/seamless-motion-queue.md)
    GET  /health     -> {"model", "loaded", "busy", ...}

Rewritten from _old/pipeline-network-osc/kimodo_service_handoff_osc_v3.py (left untouched).
Kept: FastAPI, the model loaded once and kept warm, an asyncio.Lock so a generation is
never interrupted or overlapped, the shared HF cache, a timing log. Dropped: all OSC
streaming, all quaternion swizzling, the WSL gateway lookup. This service returns raw
Kimodo data and knows nothing about Manny - every retarget step lives on Windows.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import sys
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kimodo_chaining as chaining  # noqa: E402
import kimodo_contract as contract  # noqa: E402  (same file the Windows client uses)
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import Response  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

TIMING_LOG = HERE / "timing_log.txt"
SERVER_CACHE_SIZE = 32
FORBIDDEN_HOSTS = {"0.0.0.0", "::", ""}


# Module level, not inside build_app: with postponed annotations FastAPI resolves the
# endpoint's `body: GenerateBody` against module globals.
class GenerateBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)
    seed: int | None = None
    num_frames: int = Field(default=round(contract.DEFAULT_SECONDS * contract.KIMODO_FPS), ge=1,
                            le=round(contract.MAX_SECONDS * contract.KIMODO_FPS))
    steps: int = Field(default=contract.DEFAULT_STEPS, ge=1, le=1000)
    model: str = contract.DEFAULT_MODEL
    history: str | None = None        # contract v2: base64 MotionWindow the clip continues
    closing: str | None = None        # contract v2: base64 MotionWindow the clip ends on


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 (with the SSH tunnel) or the Tailscale IP. Never 0.0.0.0.")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--model", default=contract.DEFAULT_MODEL)
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--hf-home", default=os.environ.get("HF_HOME", "/opt/huggingface_cache"),
                    help="shared Hugging Face cache, so the weights are not downloaded per user")
    # Kimodo reads these from the environment (kimodo/model/loading.py): the text encoder
    # (LLM2Vec, the slow, memory-heavy part) on the CPU, or as a separate service.
    ap.add_argument("--text-encoder-device", default=None, help="sets TEXT_ENCODER_DEVICE, e.g. cpu")
    ap.add_argument("--text-encoder-url", default=None,
                    help="sets TEXT_ENCODER_URL and TEXT_ENCODER_MODE=api (Kimodo's TextEncoderAPI)")
    args = ap.parse_args(argv)
    if args.host in FORBIDDEN_HOSTS:
        ap.error(f"refusing to bind {args.host!r}: use 127.0.0.1 or the Tailscale IP (CLAUDE.md invariant 10)")
    return args


def log_timing(**fields) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] " + " | ".join(f"{k}={v}" for k, v in fields.items())
    print("   " + line)
    try:
        with TIMING_LOG.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError as e:
        print(f"   (timing log not written: {e})")


class _TimedTextEncoder:
    """Wraps model.text_encoder on OUR instance (the kimodo package is not modified) to time
    the text encoding apart from the denoising: __call__ encodes inside _generate, so this
    is the only way without calling Kimodo's private API."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.seconds = 0.0

    def __call__(self, *args, **kwargs):
        t0 = time.perf_counter()
        out = self.inner(*args, **kwargs)
        self.seconds += time.perf_counter() - t0
        return out

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _install_text_timer(model) -> _TimedTextEncoder | None:
    enc = getattr(model, "text_encoder", None)
    if enc is None:
        return None
    timer = _TimedTextEncoder(enc)
    try:
        # A registered torch submodule refuses a non-Module; then there is no split timing.
        setattr(model, "text_encoder", timer)
    except (TypeError, AttributeError) as e:
        print(f"   (text-encoder timing not available: {e})")
        return None
    return timer


def _np(x):
    """Kimodo returns torch tensors (or numpy with return_numpy=True); drop the batch dim."""
    import numpy as np
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    x = np.asarray(x)
    return x[0] if x.ndim >= 1 and x.shape[0] == 1 else x


class Generator:
    """The warm model. Only ever called with the lock held, from a worker thread."""

    def __init__(self, model_name: str, device: str | None) -> None:
        self.model_name = model_name
        self.device_arg = device
        self.model = None
        self.skeleton = None
        self.device = None
        self.kimodo_version = "unknown"
        self.text_timer: _TimedTextEncoder | None = None
        self.backend: chaining.KimodoBackend | None = None
        self.last_meta: dict = {}

    def load(self) -> None:
        import torch
        from kimodo.model.load_model import load_model
        try:
            from importlib.metadata import version
            self.kimodo_version = version("kimodo")
        except Exception:
            pass
        self.device = self.device_arg or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            print("WARNING: no CUDA device - generation will be very slow")
        t0 = time.time()
        print(f"Loading {self.model_name} on {self.device} ...")
        self.model = load_model(self.model_name, device=self.device)
        self.model.eval()
        self.skeleton = self.model.output_skeleton
        self.text_timer = _install_text_timer(self.model)
        self.backend = chaining.KimodoBackend(self.model)
        print(f"Model loaded in {time.time() - t0:.1f} s (kimodo {self.kimodo_version}, "
              f"{self.model.fps:g} fps)")

    def generate(self, req: contract.GenerationRequest) -> tuple[bytes, float]:
        import numpy as np
        import torch
        random.seed(req.seed)
        np.random.seed(req.seed % (2**32))
        torch.manual_seed(req.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(req.seed)

        if self.text_timer is not None:
            self.text_timer.seconds = 0.0
        t0 = time.time()
        extra: dict = {}
        if req.history is not None or req.closing is not None:
            # Chained: the history overlap is generated and dropped, a closing window kept.
            arrays, info = chaining.generate_segment(self.backend, req)
            extra = info.to_meta()
        else:
            # Plain, exactly as in contract v1 (same call, same cache key).
            with torch.no_grad():
                out = self.model(prompts=[req.prompt], num_frames=req.num_frames,
                                 num_denoising_steps=req.steps,
                                 post_processing=True)   # foot-skate cleanup; stays on (invariant 11)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            arrays = {k: _np(out[k]) for k in chaining.OUTPUT_KEYS}
        gen_s = time.time() - t0
        if self.text_timer is not None:
            extra["text_encoding_s"] = round(self.text_timer.seconds, 3)

        clip = contract.KimodoClip(
            global_rot_mats=arrays["global_rot_mats"],
            root_positions=arrays["root_positions"],
            posed_joints=arrays["posed_joints"],
            foot_contacts=arrays["foot_contacts"],
            smooth_root_pos=arrays["smooth_root_pos"],   # v2: lets this clip be continued
            fps=float(getattr(self.model, "fps", contract.KIMODO_FPS)),
            bone_order_names=list(self.skeleton.bone_order_names),
            meta={**req.to_json(), "generation_s": round(gen_s, 3), "kimodo_version": self.kimodo_version,
                  "created": datetime.now().isoformat(timespec="seconds"), **extra},
        )
        self.last_meta = clip.meta
        data = contract.pack(clip)
        contract.unpack(data)   # never send what the client would refuse
        return data, gen_s


def build_app(gen: Generator):
    state = {"lock": None, "started": time.time()}
    results: OrderedDict[str, bytes] = OrderedDict()

    @asynccontextmanager
    async def lifespan(_app):
        state["lock"] = asyncio.Lock()
        gen.load()            # before the socket accepts anything: no half-loaded requests
        yield

    app = FastAPI(title="Kimodo service", version=str(contract.CONTRACT_VERSION), lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok", "model": gen.model_name, "loaded": gen.model is not None,
                "busy": state["lock"].locked(), "device": gen.device, "kimodo_version": gen.kimodo_version,
                "contract_version": contract.CONTRACT_VERSION, "fps": contract.KIMODO_FPS,
                "defaults": {"steps": contract.DEFAULT_STEPS, "seconds": contract.DEFAULT_SECONDS},
                "uptime_s": round(time.time() - state["started"], 1)}

    @app.post("/generate")
    async def generate(body: GenerateBody):
        if body.model != gen.model_name:
            raise HTTPException(409, f"this service runs {gen.model_name}, request asked for {body.model}")
        seed = body.seed if body.seed is not None else random.randrange(2**31)
        try:
            history = contract.MotionWindow.from_b64(body.history) if body.history else None
            closing = contract.MotionWindow.from_b64(body.closing) if body.closing else None
            req = contract.GenerationRequest(prompt=contract.GenerationRequest.normalize_prompt(body.prompt),
                                             seed=seed, num_frames=body.num_frames, steps=body.steps,
                                             model=body.model, history=history, closing=closing)
            req.check_length()
        except (contract.ContractError, ValueError) as e:
            raise HTTPException(422, str(e)[:300]) from None
        key = req.cache_key()
        print(f"\n[request] {req.prompt!r} seed={seed} frames={req.num_frames} steps={req.steps}"
              f" history={req.history_frames} closing={req.closing.num_frames if req.closing else 0}")

        t_wait = time.time()
        async with state["lock"]:
            queue_s = time.time() - t_wait
            if key in results:
                # The client timed out on an earlier identical request while the GPU kept
                # going; the retry gets that result instead of a second generation.
                results.move_to_end(key)
                data, gen_s, cache, meta = results[key], 0.0, "hit", {}
            else:
                try:
                    data, gen_s = await asyncio.to_thread(gen.generate, req)
                except Exception as e:
                    print(f"[failure] {type(e).__name__}: {e}")
                    raise HTTPException(500, f"generation failed: {type(e).__name__}: {e}"[:300]) from None
                meta = gen.last_meta      # read under the lock: the next request may overwrite it
                results[key] = data
                while len(results) > SERVER_CACHE_SIZE:
                    results.popitem(last=False)
                cache = "miss"

        # The seam errors (how exactly the clip met its windows) and the text-encoding share.
        seam = {k: meta.get(k) for k in ("text_encoding_s", "history_error_cm", "closing_error_cm")
                if meta.get(k) is not None}
        log_timing(prompt=repr(req.prompt)[:60], seed=seed, frames=req.num_frames, steps=req.steps,
                   history=req.history_frames, queue_s=f"{queue_s:.3f}", generation_s=f"{gen_s:.3f}",
                   bytes=len(data), cache=cache, **seam)
        return Response(content=data, media_type="application/octet-stream",
                        headers={"X-Generation-Seconds": f"{gen_s:.3f}", "X-Queue-Seconds": f"{queue_s:.3f}",
                                 "X-Seed": str(seed), "X-Cache": cache})

    return app


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ["HF_HOME"] = args.hf_home      # before kimodo/transformers are imported
    if args.text_encoder_device:
        os.environ["TEXT_ENCODER_DEVICE"] = args.text_encoder_device
    if args.text_encoder_url:
        os.environ["TEXT_ENCODER_URL"] = args.text_encoder_url
        os.environ["TEXT_ENCODER_MODE"] = "api"
    import uvicorn
    app = build_app(Generator(args.model, args.device))
    print(f"Kimodo service on http://{args.host}:{args.port} (Ctrl+C or logging out stops it)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
