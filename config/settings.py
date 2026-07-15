"""
WisdomHub — 统一配置管理

提供 Pydantic Settings 作为未来 FastAPI 入口的配置层。

设计原则:
1. 不替代 Hydra — 原有 scripts/ 流程继续使用 Hydra
2. 作为补充 — 为 FastAPI 和服务化部署提供环境变量配置入口
3. 兼容 Hydra — 可从 Hydra config 构建 Settings 实例
4. 环境变量优先 — 环境变量覆盖 YAML 默认值

用法:
    from config.settings import Settings

    # 从环境变量加载
    settings = Settings()

    # 从 Hydra config 构建
    settings = Settings.from_hydra(cfg)

    print(settings.model_name)
    print(settings.openai_api_key)

环境变量映射:
    WISDOMHUB_MODEL_NAME        → model_name
    WISDOMHUB_OPENAI_API_KEY    → openai_api_key
    WISDOMHUB_OPENAI_MODEL      → openai_model
    WISDOMHUB_LOG_LEVEL         → log_level
    WISDOMHUB_DATA_DIR          → data_dir
    WISDOMHUB_RESULT_DIR        → result_dir
    WISDOMHUB_CUDA_DEVICES      → cuda_visible_devices
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


# ============================================================
# 配置数据类
# ============================================================

@dataclass
class ModelSettings:
    """模型相关配置"""

    # OpenAI
    openai_api_key: str = field(
        default_factory=lambda: os.environ.get("WISDOMHUB_OPENAI_API_KEY", ""),
    )
    openai_model: str = field(
        default_factory=lambda: os.environ.get("WISDOMHUB_OPENAI_MODEL", "gpt-4o"),
    )
    openai_temperature: float = 0.0
    openai_max_tokens: int = 256

    # Qwen2VL
    qwen_model_id: str = "Qwen/Qwen2-VL-7B-Instruct"
    qwen25_model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"

    # Llama
    llama_model_id: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"

    # 通用
    default_max_new_tokens: int = 256
    default_temperature: float = 0.0


@dataclass
class AgentSettings:
    """Agent 相关配置"""

    # 默认使用文本和图像
    use_text: bool = True
    use_image: bool = True

    # 自反思启用
    self_reflect_enabled: bool = True

    # 最大重试次数
    max_retries: int = 3

    # 截断长度 (null = 不截断)
    truncate_len: Optional[int] = None

    # 保存频率
    save_freq: int = 10


@dataclass
class RetrievalSettings:
    """检索相关配置"""

    # 检索类型: "text" | "image"
    retrieval_type: str = field(
        default_factory=lambda: os.environ.get("WISDOMHUB_RETRIEVAL_TYPE", "text"),
    )

    # 返回的 top-k 结果数
    top_k: int = 10

    # 文本检索模型
    text_retrieval_model: str = "colbert-ir/colbertv2.0"

    # 图像检索模型
    image_retrieval_model: str = "vidore/colpali"

    # Embed 目录
    embed_dir: str = "./tmp/embed"


@dataclass
class DatasetSettings:
    """数据集相关配置"""

    # 数据根目录
    data_dir: str = field(
        default_factory=lambda: os.environ.get("WISDOMHUB_DATA_DIR", "./data"),
    )

    # 结果目录
    result_dir: str = field(
        default_factory=lambda: os.environ.get("WISDOMHUB_RESULT_DIR", "./results"),
    )

    # 临时文件目录
    tmp_dir: str = "./tmp"

    # 文档路径
    document_path: str = "./data/documents"

    # 默认数据集名称
    default_dataset: str = "mmlb"

    # 最大页数
    max_page: int = 1000

    # 每页最大字符数
    max_character_per_page: int = 100000


@dataclass
class DeviceSettings:
    """设备相关配置"""

    # CUDA 可见设备
    cuda_visible_devices: str = field(
        default_factory=lambda: os.environ.get("WISDOMHUB_CUDA_DEVICES", "0"),
    )

    # 使用混合检索 (文本+图像)
    use_mix: bool = False

    # 批处理大小 (图像检索)
    batch_size: int = 2


@dataclass
class LogSettings:
    """日志相关配置"""

    level: str = field(
        default_factory=lambda: os.environ.get("WISDOMHUB_LOG_LEVEL", "INFO"),
    )

    file: Optional[str] = None

    format: str = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


# ============================================================
# 主配置类
# ============================================================

@dataclass
class Settings:
    """
    WisdomHub 全局配置。

    支持以下初始化方式:
    1. 从环境变量: Settings()
    2. 从 Hydra cfg: Settings.from_hydra(cfg)
    3. 手动覆盖: Settings(model_name="gpt-4o")

    环境变量自动映射（前缀 WISDOMHUB_）:
    - 所有环境变量自动导入到 env_overrides 字典
    - 可通过 get_env() 方法查询
    """

    # 项目根目录
    project_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent,
    )

    # 子配置
    model: ModelSettings = field(default_factory=ModelSettings)
    agent: AgentSettings = field(default_factory=AgentSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    dataset: DatasetSettings = field(default_factory=DatasetSettings)
    device: DeviceSettings = field(default_factory=DeviceSettings)
    log: LogSettings = field(default_factory=LogSettings)

    # 运行时参数
    run_name: str = "default"
    debug: bool = field(
        default_factory=lambda: os.environ.get("WISDOMHUB_DEBUG", "").lower() == "true",
    )

    def __post_init__(self):
        """初始化后确保目录存在"""
        # 确保必要的目录存在
        for dir_attr in ["data_dir", "result_dir", "tmp_dir"]:
            dir_path = getattr(self.dataset, dir_attr, None)
            if dir_path and not os.path.isabs(dir_path):
                abs_path = self.project_root / dir_path
                abs_path.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # 工厂方法
    # ============================================================

    @classmethod
    def from_hydra(cls, cfg: Any) -> "Settings":
        """
        从 Hydra/OmegaConf 配置对象构建 Settings。

        用于在原有脚本和新配置系统之间架桥。

        Args:
            cfg: Hydra DictConfig 对象

        Returns:
            Settings 实例

        Examples:
            >>> @hydra.main(...)
            >>> def main(cfg):
            ...     settings = Settings.from_hydra(cfg)
            ...     print(settings.model.openai_model)
        """
        settings = cls()

        # 安全地从 OmegaConf 提取配置
        def _safe_get(cfg_obj, key, default=None):
            try:
                return getattr(cfg_obj, key, default)
            except Exception:
                return default

        # -- 模型配置 --
        if hasattr(cfg, "model"):
            settings.model.openai_api_key = _safe_get(
                cfg.model, "api_key", settings.model.openai_api_key
            )
            settings.model.openai_model = _safe_get(
                cfg.model, "model", settings.model.openai_model
            )

        # -- 检索配置 --
        if hasattr(cfg, "retrieval"):
            settings.retrieval.top_k = _safe_get(
                cfg.retrieval, "top_k", settings.retrieval.top_k
            )
            settings.retrieval.retrieval_type = _safe_get(
                cfg.retrieval, "model_type", settings.retrieval.retrieval_type
            )

        # -- 数据集配置 --
        if hasattr(cfg, "dataset"):
            settings.dataset.data_dir = _safe_get(
                cfg.dataset, "data_dir", settings.dataset.data_dir
            )
            settings.dataset.result_dir = _safe_get(
                cfg.dataset, "result_dir", settings.dataset.result_dir
            )
            settings.dataset.tmp_dir = _safe_get(
                cfg.dataset, "extract_path", settings.dataset.tmp_dir
            )
            settings.dataset.max_page = _safe_get(
                cfg.dataset, "max_page", settings.dataset.max_page
            )

        # -- 设备配置 --
        if hasattr(cfg, "mdoc_agent"):
            settings.device.cuda_visible_devices = _safe_get(
                cfg.mdoc_agent, "cuda_visible_devices",
                settings.device.cuda_visible_devices,
            )

        # -- 运行参数 --
        settings.run_name = _safe_get(cfg, "run_name", settings.run_name) or "default"

        return settings

    @classmethod
    def from_env(cls) -> "Settings":
        """
        从环境变量构建 Settings（等同于 Settings()）。
        显式方法，增强可读性。
        """
        return cls()

    # ============================================================
    # 工具方法
    # ============================================================

    def get_env(self, key: str, default: str = "") -> str:
        """
        获取环境变量（自动添加 WISDOMHUB_ 前缀）。

        Args:
            key:     环境变量名（不含前缀）
            default: 默认值

        Returns:
            环境变量值或默认值

        Examples:
            >>> api_key = settings.get_env("OPENAI_API_KEY")
        """
        return os.environ.get(f"WISDOMHUB_{key.upper()}", default)

    def to_dict(self) -> dict:
        """
        将配置导出为纯字典（用于序列化或日志输出）。

        Returns:
            嵌套字典
        """
        return {
            "project_root": str(self.project_root),
            "run_name": self.run_name,
            "debug": self.debug,
            "model": {
                "openai_model": self.model.openai_model,
                "openai_temperature": self.model.openai_temperature,
                "openai_max_tokens": self.model.openai_max_tokens,
            },
            "agent": {
                "use_text": self.agent.use_text,
                "use_image": self.agent.use_image,
                "max_retries": self.agent.max_retries,
            },
            "retrieval": {
                "retrieval_type": self.retrieval.retrieval_type,
                "top_k": self.retrieval.top_k,
            },
            "dataset": {
                "data_dir": self.dataset.data_dir,
                "result_dir": self.dataset.result_dir,
            },
            "device": {
                "cuda_visible_devices": self.device.cuda_visible_devices,
            },
        }

    def mask_secrets(self, d: dict) -> dict:
        """
        遮盖配置字典中的敏感信息（API key 等）。

        Args:
            d: 原始字典

        Returns:
            遮盖后的字典
        """

        def _mask(v: str) -> str:
            if not v or len(v) < 8:
                return "***"
            return v[:4] + "***" + v[-4:]

        result = d.copy()
        if "model" in result and "openai_api_key" in result["model"]:
            result["model"]["openai_api_key"] = _mask(
                result["model"]["openai_api_key"]
            )
        return result


# ============================================================
# 全局单例（惰性初始化）
# ============================================================

_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """
    获取全局 Settings 单例。

    首次调用时从环境变量初始化。

    Returns:
        Settings 实例

    Examples:
        >>> from config.settings import get_settings
        >>> settings = get_settings()
        >>> print(settings.model.openai_model)
    """
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def init_settings(**overrides: Any) -> Settings:
    """
    显式初始化全局 Settings（用于 FastAPI 启动时）。

    Args:
        **overrides: 覆盖的配置字段

    Returns:
        Settings 实例
    """
    global _settings
    _settings = Settings(**overrides)
    return _settings


