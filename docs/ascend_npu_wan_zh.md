# 昇腾 NPU 上运行 Wan2.2-TI2V（DiffSynth-Engine）

面向 **华为昇腾 NPU** 的接入说明、已验证配置与测试方法。默认 CUDA 行为保持不变；NPU 相关逻辑通过 `device_type == "npu"`、`torch.npu` 与 HCCL 分支接入。

## 1. 环境与依赖

- **Python** 3.10+
- **CANN**、**torch_npu**（与 PyTorch 主版本对齐）
- **HCCL** 可用（多卡）
- **yunchang**（Linux，序列并行；Wan DiT 内 `sequence_parallel` 依赖）
- 安装：

```bash
cd Diffsynth-Engine
pip install -e .
```

## 2. 权重目录

环境变量 **`WEIGHT_DIR`** 指向 Wan2.2-TI2V-5B 类目录，需包含例如：

| 文件 | 说明 |
|------|------|
| `diffusion_pytorch_model-*-of-*.safetensors` | DiT 分片 |
| `models_t5_umt5-xxl-enc-bf16.pth`（或等价） | T5 编码器 |
| `Wan2.2_VAE.pth`（或 safetensors 版 VAE） | VAE |

## 3. 单卡示例

```bash
conda activate <your-env>
cd Diffsynth-Engine
export WEIGHT_DIR=/path/to/Wan2.2-TI2V-5B-BF16
PYTHONUNBUFFERED=1 python -u examples/wan_ti2v_npu.py
```

快速冒烟（17 帧、352×640、步数由脚本内 smoke 逻辑决定）：

```bash
PERF_SMOKE=1 PYTHONUNBUFFERED=1 python -u examples/wan_ti2v_npu.py
```

- 输出路径：`WAN_NPU_OUT`（默认 `wan_ti2v_npu.mp4`）
- 配置要点：`device="npu"`，`AttnImpl.SDPA`
- 分布式未初始化时 `seed` 可选；多卡下管线要求固定 `seed`

## 4. 多卡：两种启动方式

`WAN_PARALLELISM` 仅支持 **1 / 2 / 4 / 8**。多卡时 DiT 默认 **FSDP** + **HCCL**，序列并行 + **yunchang** 进程组。

### 4.1 默认：库内 `ParallelWrapper`（`mp.spawn`）

```bash
export WEIGHT_DIR=/path/to/Wan2.2-TI2V-5B-BF16
export WAN_PARALLELISM=4
PYTHONUNBUFFERED=1 python -u examples/wan_ti2v_npu_multi.py
```

### 4.2 推荐（多卡稳定性更好）：`torchrun` / `torch.distributed.run`

当环境中存在 **`LOCAL_RANK`**（由 launcher 注入）时，**不再**二次 spawn，在当前进程内 `env://` 初始化 HCCL，与 PyTorch 官方多进程方式一致。

```bash
export WEIGHT_DIR=/path/to/Wan2.2-TI2V-5B-BF16
export WAN_PARALLELISM=4
export WAN_NUM_FRAMES=61
export WAN_NUM_INFERENCE_STEPS=20
export WAN_NPU_OUT=/tmp/wan_4c_61f_20s.mp4

python -m torch.distributed.run --standalone --nproc_per_node=4 \
  examples/wan_ti2v_npu_multi.py
```

等价：

```bash
torchrun --standalone --nproc_per_node=4 examples/wan_ti2v_npu_multi.py
```

**注意**：`--nproc_per_node` 必须等于 `WAN_PARALLELISM`（及配置中的 `parallelism`）。

### 4.3 多卡环境变量摘要

| 变量 | 含义 |
|------|------|
| `WEIGHT_DIR` | 权重根目录 |
| `WAN_PARALLELISM` | 并行度 1/2/4/8 |
| `WAN_NUM_FRAMES` | 帧数，需满足 `(num_frames-1) % 4 == 0` |
| `WAN_NUM_INFERENCE_STEPS` | 去噪步数 |
| `WAN_NPU_OUT` | 输出 MP4（仅 global rank 0 写入） |
| `PERF_SMOKE=1` | 小分辨率、少帧冒烟 |
| `WAN_NPU_DISABLE_FSDP=1` | 关闭 FSDP（易 OOM，仅排障） |

### 4.4 NPU 适配要点（实现侧摘要）

- **`init_process_group`（NPU）**：不传 `device_id`，仅 **`CUDA`** 传 `device_id`；仍调用 `set_current_device`，避免 HCCL 子组 / `new_group` 与设备绑定冲突。
- **序列并行 `all_gather`**：在 NPU 上对参与张量使用 `resolve_sp_group_for_sequence_parallel_collective(tensor)`，优先 yunchang 的 **`ULYSSES_PG`**，避免与 `SP_GROUP` 重复建通信器导致 HCCL 异常。
- **`long_context_attention`（NPU）**：不走 yunchang 的 `_scaled_dot_product_efficient_attention`；使用 **all_gather + `torch.nn.functional.scaled_dot_product_attention`** 再按序列切回本地块。
- **yunchang `AttnType`**：兼容仅有 `TORCH`、无 `TORCH_EFFICIENT` 的版本。

## 5. 测试方法与验收建议

### 5.1 最小冒烟（多卡）

```bash
export WEIGHT_DIR=...
export WAN_PARALLELISM=4
PERF_SMOKE=1 WAN_NPU_OUT=/tmp/wan_multi_smoke.mp4 \
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  examples/wan_ti2v_npu_multi.py
```

预期：进程退出码 0，`WAN_NPU_OUT` 或默认路径生成可读 MP4。

### 5.2 回归配置（与实验室一次跑通配置对齐）

- **4 卡**，**61 帧**，**20 步**，**480×832**，**torchrun**：

```bash
export WEIGHT_DIR=...
export WAN_PARALLELISM=4
export WAN_NUM_FRAMES=61
export WAN_NUM_INFERENCE_STEPS=20
export WAN_NPU_OUT=/tmp/wan_4c_61f_20s.mp4
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  examples/wan_ti2v_npu_multi.py
```

预期：EXIT=0；耗时随 CANN/机型/是否首次编译变化，可作基线对比。

### 5.3 单卡快速检查

```bash
PERF_SMOKE=1 python -u examples/wan_ti2v_npu.py
```

### 5.4 常见问题

- **HCCL / `hcclCommInitRootInfoConfig` / Ranktable**：检查网卡与 **`HCCL_SOCKET_IFNAME`**、对端进程是否存活；多卡优先 **`torchrun`**。
- **Watchdog 与超时**：可调整 **`NCCL_TIMEOUT_SEC`**（本仓库用于进程组 `init` 超时）。
- 进程退出时 **TBE / semaphore** 类告警：若视频已写出，多为清理阶段噪声。

## 6. 参考性能（单次实验，仅供参考）

| 场景 | 配置 | 量级（示例） |
|------|------|----------------|
| 多卡 torchrun | PERF_SMOKE=1，4 卡 | 去噪+VAE 约数十秒级 |
| 多卡 torchrun | 61 帧，20 步，480×832，4 卡 | 推理约 1.5–2 分钟级（视环境） |

请以本机复测为准。

## 7. 相关源码入口

| 模块 | 路径 |
|------|------|
| 设备 / 后端 | `diffsynth_engine/utils/platform.py` |
| 并行、torchrun 初始化、FSDP 包装 | `diffsynth_engine/utils/parallel.py` |
| 进程组 / SP 解析 | `diffsynth_engine/utils/process_group.py` |
| 权重 `.pth/.pt` | `diffsynth_engine/pipelines/base.py` |
| NPU 长序列注意力 | `diffsynth_engine/models/basic/attention.py` |
| Wan 多卡入口 | `diffsynth_engine/pipelines/wan_video.py` |
| 示例 | `examples/wan_ti2v_npu.py`、`examples/wan_ti2v_npu_multi.py` |
