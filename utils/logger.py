"""
WisdomHub — 统一日志系统

用法:
    from utils.logger import get_logger

    logger = get_logger(__name__)
    logger.info("这是一条信息日志")
    logger.warning("这是一条警告")
    logger.error("这是一条错误", exc_info=True)

特性:
- 统一的日志格式 (时间 | 级别 | 模块 | 消息)
- 同时输出到控制台和文件
- 支持 INFO / WARNING / ERROR 三个级别
- 兼容 Python logging 生态
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

# ============================================================
# 默认配置
# ============================================================

DEFAULT_LOG_FORMAT = (
    "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
)
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEFAULT_LOG_LEVEL = os.environ.get("WISDOMHUB_LOG_LEVEL", "INFO").upper()

# 日志文件目录
_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

# 全局标志：是否已初始化根日志
_log_initialized: bool = False


# ============================================================
# 初始化
# ============================================================

def _init_root_logger(
    log_level: str = DEFAULT_LOG_LEVEL,
    log_file: Optional[str] = None,
    log_format: str = DEFAULT_LOG_FORMAT,
    date_format: str = DEFAULT_DATE_FORMAT,
) -> None:
    """
    初始化根日志配置（仅执行一次）。

    Args:
        log_level:  日志级别 (DEBUG/INFO/WARNING/ERROR)
        log_file:   日志文件路径；为 None 则自动按日期命名
        log_format: 日志格式字符串
        date_format: 时间格式字符串
    """
    global _log_initialized
    if _log_initialized:
        return

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level, logging.INFO))

    # 清除已有 handler，避免重复输出
    root_logger.handlers.clear()

    # ---- 控制台 handler ----
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level, logging.INFO))
    console_fmt = logging.Formatter(log_format, datefmt=date_format)
    console_handler.setFormatter(console_fmt)
    root_logger.addHandler(console_handler)

    # ---- 文件 handler ----
    if log_file is None:
        _LOG_DIR.mkdir(parents=True, exist_ok=True)
        date_str = datetime.now().strftime("%Y%m%d")
        log_file = str(_LOG_DIR / f"wisdomhub_{date_str}.log")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)  # 文件记录 DEBUG 及以上
    file_fmt = logging.Formatter(log_format, datefmt=date_format)
    file_handler.setFormatter(file_fmt)
    root_logger.addHandler(file_handler)

    _log_initialized = True

    # 告知日志文件位置
    root_logger.info("日志系统初始化完成，文件: %s", log_file)


# ============================================================
# 公共接口
# ============================================================

def get_logger(name: str, log_level: Optional[str] = None) -> logging.Logger:
    """
    获取指定名称的 Logger 实例。

    Args:
        name:      Logger 名称（推荐使用 __name__）
        log_level: 可选的日志级别覆盖；为 None 则使用全局配置

    Returns:
        logging.Logger 实例

    Examples:
        >>> logger = get_logger(__name__)
        >>> logger.info("Agent 启动")
        >>> logger.error("模型调用失败", exc_info=True)
    """
    # 首次调用时初始化根日志
    if not _log_initialized:
        _init_root_logger()

    logger = logging.getLogger(name)

    if log_level is not None:
        logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    return logger


def configure_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None,
) -> None:
    """
    显式配置日志系统（用于 FastAPI 入口等场景）。

    Args:
        log_level: 日志级别
        log_file:  日志文件路径
    """
    global _log_initialized
    _log_initialized = False
    _init_root_logger(log_level=log_level, log_file=log_file)


# ============================================================
# 模块自测试
# ============================================================

if __name__ == "__main__":
    logger = get_logger("test")
    logger.info("这是一条 INFO 日志")
    logger.warning("这是一条 WARNING 日志")
    logger.error("这是一条 ERROR 日志")
    print("[OK] logger.py 自测试通过")
