"""
WisdomHub — GPU/CPU 设备管理

统一管理 PyTorch 设备状态，替代散落各处的 torch.cuda.empty_cache()。

当前项目中的 GPU 管理散落在:
- models/base_model.py: clean_up() → torch.cuda.empty_cache()
- agents/multi_agent_system.py: 多处 torch.cuda.empty_cache()
- scripts/predict.py: 直接设置 CUDA_VISIBLE_DEVICES

本模块为新代码提供统一入口。原有代码保持不变。

用法:
    from utils.device import get_device, clear_gpu_cache, set_gpu_devices

    device = get_device()
    clear_gpu_cache()
    set_gpu_devices("0,1")
"""

import os
import sys
from pathlib import Path
from typing import Optional

# Ensure project root is on sys.path for direct script execution
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


# ============================================================
# 设备检测
# ============================================================

def is_cuda_available() -> bool:
    """
    检查 CUDA 是否可用。

    Returns:
        True 如果 PyTorch CUDA 可用
    """
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def get_device_count() -> int:
    """
    获取可用 GPU 数量。

    Returns:
        GPU 数量，如果 CUDA 不可用则返回 0
    """
    if not is_cuda_available():
        return 0
    import torch

    return torch.cuda.device_count()


def get_device(device_id: Optional[int] = None) -> "torch.device":
    """
    获取 PyTorch 设备。

    优先级: CUDA > MPS (macOS) > CPU

    Args:
        device_id: GPU 设备 ID（None 表示自动选择 cuda:0 或第一个可用设备）

    Returns:
        torch.device 实例

    Examples:
        >>> device = get_device()
        >>> model.to(device)
        >>> tensor = torch.tensor([1, 2, 3]).to(device)
    """
    try:
        import torch
    except ImportError:
        logger.warning("PyTorch 未安装，返回字符串 'cpu' 作为设备标识")
        return "cpu"  # type: ignore[return-value]

    if torch.cuda.is_available():
        if device_id is not None and device_id < torch.cuda.device_count():
            device = torch.device(f"cuda:{device_id}")
        else:
            device = torch.device("cuda")  # 默认 cuda:0
        logger.info("使用 GPU 设备: %s", device)
        return device

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        logger.info("使用 Apple MPS 设备")
        return torch.device("mps")

    logger.info("使用 CPU 设备")
    return torch.device("cpu")


# ============================================================
# GPU 管理
# ============================================================

def set_gpu_devices(gpu_ids: str) -> None:
    """
    设置可见 GPU 设备。

    应在导入 PyTorch 之前调用（设置 CUDA_VISIBLE_DEVICES 环境变量）。

    Args:
        gpu_ids: GPU ID 列表，逗号分隔，如 "0,1,2,3" 或 "0"

    Examples:
        >>> set_gpu_devices("0,1")  # 使用 GPU 0 和 1
    """
    logger.info("设置 CUDA_VISIBLE_DEVICES=%s", gpu_ids)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids


def clear_gpu_cache() -> None:
    """
    清理 GPU 显存缓存。

    封装 torch.cuda.empty_cache()，PyTorch 未安装时静默跳过。

    应在以下时机调用:
    - 模型推理完成后
    - OOM 错误恢复时
    - 批量处理每个样本之间

    Examples:
        >>> clear_gpu_cache()  # 释放 GPU 缓存
    """
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.debug("GPU 缓存已清理")
    except ImportError:
        pass  # PyTorch 未安装，无需处理


def get_gpu_memory_info(device_id: int = 0) -> dict:
    """
    获取 GPU 显存使用信息。

    Args:
        device_id: GPU 设备 ID

    Returns:
        字典包含:
        - total_mb: 总显存 (MB)
        - used_mb: 已用显存 (MB)
        - free_mb: 剩余显存 (MB)
        - gpu_name: GPU 名称

    Examples:
        >>> info = get_gpu_memory_info(0)
        >>> print(f"已用: {info['used_mb']}MB / {info['total_mb']}MB")
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return {"error": "CUDA 不可用"}

        total = torch.cuda.get_device_properties(device_id).total_memory
        reserved = torch.cuda.memory_reserved(device_id)
        allocated = torch.cuda.memory_allocated(device_id)
        gpu_name = torch.cuda.get_device_name(device_id)

        return {
            "gpu_name": gpu_name,
            "device_id": device_id,
            "total_mb": round(total / (1024**2), 1),
            "reserved_mb": round(reserved / (1024**2), 1),
            "allocated_mb": round(allocated / (1024**2), 1),
            "free_mb": round((total - reserved) / (1024**2), 1),
        }
    except ImportError:
        return {"error": "PyTorch 未安装"}
    except Exception as e:
        return {"error": str(e)}


def set_pytorch_memory_config() -> None:
    """
    设置 PyTorch 内存配置（减小碎片）。

    等同于:
        export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:64"
    """
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"
    logger.info("已设置 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64")


# ============================================================
# 模块自测试
# ============================================================

if __name__ == "__main__":
    print("=== device.py 自测试 ===\n")

    print(f"1. CUDA 可用: {is_cuda_available()}")
    print(f"2. GPU 数量: {get_device_count()}")
    print(f"3. 当前设备: {get_device()}")
    clear_gpu_cache()
    print(f"4. GPU 缓存清理: [OK]")

    if is_cuda_available():
        info = get_gpu_memory_info(0)
        print(f"5. GPU 内存: {info}")

    set_pytorch_memory_config()
    val = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    assert val == "max_split_size_mb:64"
    print("6. PyTorch 内存配置: [OK]")

    print("\n[OK] device.py 自测试通过")
