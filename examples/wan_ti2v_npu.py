"""
Wan2.2-TI2V-5B text-to-video on Huawei Ascend NPU (single card).

Requires: conda env with torch_npu (e.g. torch280_py310_diffsynth), CANN runtime.
Weights: set WEIGHT_DIR or use default path below.
"""
from __future__ import annotations

import os
import time

import torch
import torch_npu  # noqa: F401 — register NPU backend

from diffsynth_engine import WanPipelineConfig, AttnImpl
from diffsynth_engine.pipelines import WanVideoPipeline
from diffsynth_engine.utils.video import save_video

# Default weight layout (see README in model directory)
WEIGHT_DIR = os.environ.get("WEIGHT_DIR", "/data1/weights/Wan2.2-TI2V-5B-BF16")


def main():
    print("[wan_npu] starting (use PYTHONUNBUFFERED=1 or python -u for live logs)", flush=True)
    if not torch.npu.is_available():
        raise RuntimeError("NPU not available; check torch_npu and CANN.")
    print(f"[wan_npu] device_count={torch.npu.device_count()}", flush=True)

    config = WanPipelineConfig.basic_config(
        model_path=[
            f"{WEIGHT_DIR}/diffusion_pytorch_model-00001-of-00003.safetensors",
            f"{WEIGHT_DIR}/diffusion_pytorch_model-00002-of-00003.safetensors",
            f"{WEIGHT_DIR}/diffusion_pytorch_model-00003-of-00003.safetensors",
        ],
        device="npu",
        parallelism=1,
    )
    config.t5_path = f"{WEIGHT_DIR}/models_t5_umt5-xxl-enc-bf16.pth"
    config.vae_path = f"{WEIGHT_DIR}/Wan2.2_VAE.pth"
    # Prefer SDPA on Ascend; FlashAttention stacks are CUDA-oriented.
    config.dit_attn_impl = AttnImpl.SDPA

    # PERF_SMOKE=1: 17 frames / 352x640. Default: 61 frames (4n+1), 480x832, 20 steps (override via env).
    smoke = os.environ.get("PERF_SMOKE", "").lower() in ("1", "true", "yes")
    num_frames = 17 if smoke else int(os.environ.get("WAN_NUM_FRAMES", "61"))
    num_inference_steps = int(os.environ.get("WAN_NUM_INFERENCE_STEPS", "20"))
    # Wan2.2 VAE requires height,width divisible by 32
    height, width = (352, 640) if smoke else (480, 832)
    assert (num_frames - 1) % 4 == 0, "num_frames must be 4n+1"

    print("[wan_npu] loading weights (may take minutes) ...", flush=True)
    t0 = time.perf_counter()
    pipe = WanVideoPipeline.from_pretrained(config)
    t_load = time.perf_counter() - t0
    print(f"[perf] load_models: {t_load:.2f}s")

    t1 = time.perf_counter()
    video = pipe(
        prompt=(
            "A cinematic drone shot over calm ocean at golden hour, gentle waves, "
            "soft clouds, highly detailed, smooth motion."
        ),
        negative_prompt="",
        input_image=None,
        num_frames=num_frames,
        width=width,
        height=height,
        seed=42,
        num_inference_steps=num_inference_steps,
    )
    torch.npu.synchronize()
    t_infer = time.perf_counter() - t1
    print(f"[perf] inference (denoise+vae): {t_infer:.2f}s")
    print(f"[perf] total wall: {time.perf_counter() - t0:.2f}s")

    out = os.environ.get("WAN_NPU_OUT", "wan_ti2v_npu.mp4")
    save_video(video, out, fps=pipe.get_default_fps())
    print(f"Saved: {out}")

    del pipe
    torch.npu.empty_cache()


if __name__ == "__main__":
    main()
