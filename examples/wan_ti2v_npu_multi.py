"""
Wan2.2-TI2V-5B text-to-video on Huawei Ascend NPU (multi-process parallel).

Two launch modes (pick one):

1) Default — library spawns workers (``mp.spawn``)::

     python examples/wan_ti2v_npu_multi.py

2) **torchrun** — one OS process per rank, ``env://`` init (recommended if HCCL
   misbehaves with nested spawn)::

     torchrun --standalone --nproc_per_node=4 examples/wan_ti2v_npu_multi.py

   Or: ``python -m torch.distributed.run --standalone --nproc_per_node=4 ...``

Requires: conda env with torch_npu, yunchang, CANN HCCL.
"""
from __future__ import annotations

import os
import time

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from diffsynth_engine import WanPipelineConfig, AttnImpl
from diffsynth_engine.pipelines import WanVideoPipeline
from diffsynth_engine.utils.video import save_video

WEIGHT_DIR = os.environ.get("WEIGHT_DIR", "/data1/weights/Wan2.2-TI2V-5B-BF16")
PARALLELISM = int(os.environ.get("WAN_PARALLELISM", "4"))


def _launched_with_torchrun() -> bool:
    return "LOCAL_RANK" in os.environ


def _log(msg: str) -> None:
    if not _launched_with_torchrun():
        print(msg, flush=True)
        return
    if int(os.environ["LOCAL_RANK"]) == 0:
        print(msg, flush=True)


def main():
    torchrun = _launched_with_torchrun()
    _log(
        "[wan_npu_multi] starting (use PYTHONUNBUFFERED=1 or python -u for live logs)\n"
        f"[wan_npu_multi] launcher={'torchrun' if torchrun else 'ParallelWrapper(spawn)'}"
    )
    if not torch.npu.is_available():
        raise RuntimeError("NPU not available.")
    _log(f"[wan_npu_multi] parallelism={PARALLELISM} device_count={torch.npu.device_count()}")

    config = WanPipelineConfig.basic_config(
        model_path=[
            f"{WEIGHT_DIR}/diffusion_pytorch_model-00001-of-00003.safetensors",
            f"{WEIGHT_DIR}/diffusion_pytorch_model-00002-of-00003.safetensors",
            f"{WEIGHT_DIR}/diffusion_pytorch_model-00003-of-00003.safetensors",
        ],
        device="npu",
        parallelism=PARALLELISM,
    )
    config.t5_path = f"{WEIGHT_DIR}/models_t5_umt5-xxl-enc-bf16.pth"
    config.vae_path = f"{WEIGHT_DIR}/Wan2.2_VAE.pth"
    config.dit_attn_impl = AttnImpl.SDPA
    if os.environ.get("WAN_NPU_DISABLE_FSDP", "").lower() in ("1", "true", "yes"):
        config.use_fsdp = False

    smoke = os.environ.get("PERF_SMOKE", "").lower() in ("1", "true", "yes")
    num_frames = 17 if smoke else int(os.environ.get("WAN_NUM_FRAMES", "61"))
    num_inference_steps = int(os.environ.get("WAN_NUM_INFERENCE_STEPS", "20"))
    height, width = (352, 640) if smoke else (480, 832)
    assert (num_frames - 1) % 4 == 0, "num_frames must be 4n+1"

    _log("[wan_npu_multi] loading weights (may take minutes) ...")
    t0 = time.perf_counter()
    try:
        pipe = WanVideoPipeline.from_pretrained(config)
        t_load = time.perf_counter() - t0
        _log(f"[perf] load_models: {t_load:.2f}s")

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
        t_infer = time.perf_counter() - t1
        _log(f"[perf] inference: {t_infer:.2f}s")
        _log(f"[perf] total wall: {time.perf_counter() - t0:.2f}s")

        out = os.environ.get("WAN_NPU_OUT", "wan_ti2v_npu_multi.mp4")
        if (not torchrun) or dist.get_rank() == 0:
            save_video(video, out, fps=pipe.get_default_fps())
            _log(f"Saved: {out}")
    finally:
        if torchrun and dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
