# cross-platform definitions and utilities
import torch
import gc
import platform


# data type
# AMD only supports float8_e4m3fnuz
# https://onnx.ai/onnx/technical/float8.html
if torch.version.hip and "gfx94" in torch.cuda.get_device_properties(0).gcnArchName:
    DTYPE_FP8 = torch.float8_e4m3fnuz
else:
    DTYPE_FP8 = torch.float8_e4m3fn


def empty_cache():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.mps.is_available():
        torch.mps.empty_cache()
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.empty_cache()


def get_device_type(device: str | torch.device) -> str:
    if isinstance(device, torch.device):
        return device.type
    return torch.device(device).type


def synchronize_device(device_type: str) -> None:
    if device_type == "cuda":
        torch.cuda.synchronize()
    elif device_type == "npu" and hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()


def set_current_device(device_type: str, rank: int) -> None:
    if device_type == "cuda":
        torch.cuda.set_device(rank)
    elif device_type == "npu":
        torch.npu.set_device(rank)


def get_distributed_backend(device_type: str) -> str:
    if device_type == "npu":
        return "hccl"
    return "nccl"


def pin_memory(tensor: torch.Tensor):
    return tensor.pin_memory() if platform.system() == "Linux" else tensor
