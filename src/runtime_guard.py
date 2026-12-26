import os
from pathlib import Path
import random
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TMP_DIR = str(PROJECT_ROOT / "tmp")


def ensure_tmpdir(default_tmp: str = DEFAULT_TMP_DIR) -> str:
    # 优先读取环境变量TMPDIR，未设置时使用项目根目录下的临时沙箱目录
    cur_tmp = os.environ.get("TMPDIR", "").strip()
    target = cur_tmp or default_tmp
    os.makedirs(target, exist_ok=True)
    os.environ["TMPDIR"] = target
    return target


def enforce_single_gpu_and_memory_cap(
    max_memory_gb: float = 22.5,
    allowed_devices: tuple[str, ...] = ("0", "1", "2", "3"),
) -> dict:
    # 校验当前进程绑定单张可见CUDA显卡并限制单进程显存占用上限
    tmpdir = ensure_tmpdir()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible and visible not in allowed_devices:
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES必须设为单卡编号{allowed_devices}之一，当前值为: {visible!r}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("当前环境未检测到可用CUDA设备")
    device_count = torch.cuda.device_count()
    if device_count != 1:
        raise RuntimeError(f"可见CUDA设备数量必须等于1，当前数量为: {device_count}")

    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / (1024 ** 3)
    if max_memory_gb <= 0:
        raise ValueError(f"显存上限配置必须大于0GB，当前配置为: {max_memory_gb}")

    fraction = min(max_memory_gb / total_gb, 0.95)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    return {
        "cuda_visible_devices": visible or "0",
        "device_name": props.name,
        "total_memory_gb": round(total_gb, 3),
        "capped_memory_gb": round(total_gb * fraction, 3),
        "memory_fraction": round(fraction, 4),
        "tmpdir": "./tmp",
    }


def set_global_seed(seed: int) -> None:
    # 统一固定Python、NumPy与PyTorch随机种子以保证实验可复现
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_gpu_memory_stats() -> dict:
    # 读取当前可见GPU的实时显存与历史峰值显存占用
    return {
        "allocated_gb": round(torch.cuda.memory_allocated(0) / (1024 ** 3), 3),
        "reserved_gb": round(torch.cuda.memory_reserved(0) / (1024 ** 3), 3),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3),
        "max_reserved_gb": round(torch.cuda.max_memory_reserved(0) / (1024 ** 3), 3),
    }
