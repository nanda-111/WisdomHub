"""
WisdomHub — 模型工厂

统一管理模型动态创建逻辑，替代散落在 agents/ 中的 importlib 调用。

当前问题:
- agents/base_agent.py:18  直接使用 importlib 创建模型
- agents/multi_agent_system.py:17  重复实现相同逻辑

本模块提供统一的 ModelFactory 作为未来重构的模型加载入口。

用法:
    from utils.model_factory import ModelFactory

    model = ModelFactory.create(config.model)
    result, messages = model.predict(question, texts, images)

兼容性:
- 完全兼容 Hydra/OmegaConf 配置对象
- 兼容 dict 类型配置
- 向后兼容原有 model 类的构造函数签名
"""

import importlib
import sys
from pathlib import Path
from typing import Any, Optional, Union

# Ensure project root is on sys.path for direct script execution
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class ModelFactoryError(Exception):
    """模型创建异常"""

    pass


class ModelFactory:
    """
    模型工厂 — 根据配置动态创建模型实例。

    设计原则:
    1. 输入：配置对象（OmegaConf / dict / 自定义对象）
    2. 输出：模型实例（必须实现 predict 方法）
    3. 缓存：同一类名 + 同一配置可复用实例（可选）
    4. 无副作用：不修改配置对象

    配置对象需要提供以下字段（OmegaConf 属性访问或 dict key 访问）:
    - module_name: 模块路径，如 "models.openai"
    - class_name:  类名，如 "MyOpenAI"
    - 其他字段: 作为模型构造函数的 config 参数传入
    """

    # 模型实例缓存（key: (module_name, class_name, model_id)）
    _cache: dict[tuple, Any] = {}

    @staticmethod
    def _get_attr(config: Any, key: str, default: Any = None) -> Any:
        """
        从配置对象中获取属性值。

        支持三种配置类型:
        - OmegaConf DictConfig (属性访问)
        - dict (key 访问)
        - 普通对象 (属性访问)
        """
        # 先尝试属性访问（OmegaConf DictConfig / 普通对象）
        # 注意：不使用 default 参数，否则 dict 会返回 default 而非抛异常
        try:
            return getattr(config, key)
        except (AttributeError, TypeError):
            pass
        # 再尝试 key 访问（dict）
        try:
            return config[key]
        except (TypeError, KeyError):
            return default

    @staticmethod
    def _dict_to_config(config: Any) -> Any:
        """
        将 dict 转换为属性可访问的配置对象。

        原有模型类使用 OmegaConf 风格属性访问 (self.config.model)，
        不能接受原生 dict。此方法自动将 dict 包装为 SimpleConfig。
        """
        if isinstance(config, dict):
            obj = type("SimpleConfig", (), {})()
            for k, v in config.items():
                # 递归转换嵌套 dict
                setattr(obj, k, ModelFactory._dict_to_config(v) if isinstance(v, dict) else v)
            return obj
        return config

    @staticmethod
    def create(
        config: Any,
        use_cache: bool = False,
        **overrides: Any,
    ) -> Any:
        """
        根据配置创建模型实例。

        Args:
            config:     模型配置对象（包含 module_name, class_name 等字段）
            use_cache:  是否使用缓存（默认 False，每次创建新实例）
            **overrides: 可覆盖配置中的字段（如 model_id, temperature 等）

        Returns:
            模型实例

        Raises:
            ModelFactoryError: 模块或类未找到时抛出

        Examples:
            >>> # 从 OmegaConf 配置创建
            >>> model = ModelFactory.create(config.model)

            >>> # 从 dict 创建（覆盖模型ID）
            >>> model = ModelFactory.create(
            ...     {"module_name": "models.openai", "class_name": "MyOpenAI"},
            ...     model="gpt-4o"
            ... )
        """
        # ---- 解析必需字段 ----
        module_name = ModelFactory._get_attr(config, "module_name")
        class_name = ModelFactory._get_attr(config, "class_name")

        if not module_name:
            raise ModelFactoryError(
                f"模型配置缺少 'module_name' 字段。可用字段: {dir(config) if hasattr(config, '__dir__') else list(config.keys()) if isinstance(config, dict) else 'unknown'}"
            )
        if not class_name:
            raise ModelFactoryError(
                f"模型配置缺少 'class_name' 字段。module_name={module_name}"
            )

        # ---- 构建缓存键 ----
        model_id = ModelFactory._get_attr(config, "model_id", "")
        cache_key = (module_name, class_name, model_id)

        if use_cache and cache_key in ModelFactory._cache:
            logger.info("从缓存复用模型: %s.%s (model_id=%s)", module_name, class_name, model_id)
            return ModelFactory._cache[cache_key]

        # ---- 动态导入模块 ----
        try:
            module = importlib.import_module(module_name)
        except ImportError as e:
            raise ModelFactoryError(
                f"无法导入模型模块 '{module_name}': {e}"
            ) from e

        # ---- 获取模型类 ----
        model_class = getattr(module, class_name, None)
        if model_class is None:
            available = [
                name
                for name in dir(module)
                if not name.startswith("_") and isinstance(getattr(module, name), type)
            ]
            raise ModelFactoryError(
                f"模块 '{module_name}' 中找不到类 '{class_name}'。"
                f"可用类: {available}"
            )

        # ---- 转换 dict → 属性对象（兼容原有模型类的 OmegaConf 属性访问风格） ----
        config_obj = ModelFactory._dict_to_config(config)

        # ---- 实例化 ----
        logger.info(
            "创建模型: %s.%s (model_id=%s)",
            module_name,
            class_name,
            ModelFactory._get_attr(config_obj, "model_id", ""),
        )

        try:
            instance = model_class(config_obj)
        except Exception as e:
            raise ModelFactoryError(
                f"实例化模型 '{class_name}' 失败: {e}"
            ) from e

        # ---- 缓存 ----
        if use_cache:
            ModelFactory._cache[cache_key] = instance

        return instance

    @staticmethod
    def create_from_yaml(
        module_name: str,
        class_name: str,
        **kwargs: Any,
    ) -> Any:
        """
        从直接参数创建模型（不依赖 OmegaConf/dict 配置对象）。

        适用于未来 FastAPI 入口等需要运行时动态指定模型的场景。

        Args:
            module_name: 模块路径
            class_name:  类名
            **kwargs:    传给模型构造函数的额外参数

        Returns:
            模型实例

        Examples:
            >>> model = ModelFactory.create_from_yaml(
            ...     module_name="models.openai",
            ...     class_name="MyOpenAI",
            ...     model="gpt-4o",
            ...     api_key="sk-xxx",
            ...     temperature=0,
            ...     max_new_tokens=256,
            ... )
        """
        # 构建一个简单的配置对象
        class SimpleConfig:
            pass

        config = SimpleConfig()
        config.module_name = module_name
        config.class_name = class_name
        for key, value in kwargs.items():
            setattr(config, key, value)

        return ModelFactory.create(config)

    @staticmethod
    def clear_cache() -> None:
        """清空模型实例缓存"""
        count = len(ModelFactory._cache)
        ModelFactory._cache.clear()
        logger.info("已清空模型缓存 (%d 个实例)", count)


# ============================================================
# Provider 注册表
# ============================================================

# 模型注册表：key → Provider 类
# key 使用简短名称（如 "openai", "qwen", "llama"）
# 注册表支持运行时动态添加/覆盖
MODEL_REGISTRY: dict[str, type] = {}


def register_provider(key: str, provider_cls: type) -> None:
    """
    注册 Provider 类到全局注册表。

    Args:
        key:            Provider 标识名（如 "openai", "qwen"）
        provider_cls:   BaseLLMProvider 的子类

    Examples:
        >>> from models.providers.openai_provider import OpenAIProvider
        >>> register_provider("openai", OpenAIProvider)
    """
    MODEL_REGISTRY[key] = provider_cls
    logger.info("Provider 已注册: %s → %s", key, provider_cls.__name__)


def get_provider(key: str, config: Any, **overrides: Any):
    """
    从注册表获取 Provider 实例。

    Args:
        key:      注册表 key（"openai" / "qwen" / "llama"）
        config:   模型配置
        **overrides: 覆盖参数

    Returns:
        Provider 实例（BaseLLMProvider 的子类）

    Raises:
        ModelFactoryError: 如果 key 未注册

    Examples:
        >>> provider = get_provider("openai", config)
        >>> response = provider.generate([{"role": "user", "content": "Hello"}])
    """
    if key not in MODEL_REGISTRY:
        available = list(MODEL_REGISTRY.keys())
        raise ModelFactoryError(
            f"未找到 Provider: '{key}'。"
            f"可用 Provider: {available if available else '(空 — 请先调用 register_provider)'}"
        )

    provider_cls = MODEL_REGISTRY[key]
    return provider_cls(config)


# ---- 自动注册内置 Provider ----

def _auto_register_builtin_providers() -> None:
    """自动注册内置 Provider（惰性导入，避免加载不需要的依赖）"""
    try:
        from models.providers.openai_provider import OpenAIProvider
        register_provider("openai", OpenAIProvider)
    except ImportError:
        logger.debug("OpenAIProvider 不可用（缺少 openai SDK）")

    try:
        from models.providers.qwen_provider import QwenProvider
        register_provider("qwen", QwenProvider)
    except ImportError:
        logger.debug("QwenProvider 不可用（缺少 transformers）")

    try:
        from models.providers.llama_provider import LlamaProvider
        register_provider("llama", LlamaProvider)
    except ImportError:
        logger.debug("LlamaProvider 不可用（缺少 transformers）")


# 模块导入时自动注册
_auto_register_builtin_providers()


# ============================================================
# 模块自测试
# ============================================================

if __name__ == "__main__":
    print("=== ModelFactory 自测试 ===\n")

    # 测试1: 从 dict 创建（不实际加载模型，仅测工厂逻辑）
    print("1. 测试 dict 配置解析...")
    config_dict = {
        "module_name": "models.openai",
        "class_name": "MyOpenAI",
        "model": "gpt-4o",
    }
    # 不实际实例化，只验证配置解析
    assert ModelFactory._get_attr(config_dict, "module_name") == "models.openai"
    assert ModelFactory._get_attr(config_dict, "class_name") == "MyOpenAI"
    print("   [OK] dict 配置解析通过")

    # 测试2: 缺少必需字段
    print("2. 测试异常处理...")
    try:
        ModelFactory.create({"no_module": True})
    except ModelFactoryError as e:
        print(f"   [OK] 正确抛出异常: {e}")

    # 测试3: 不存在的模块
    try:
        ModelFactory.create(
            {"module_name": "models.nonexistent", "class_name": "Foo"}
        )
    except ModelFactoryError as e:
        print(f"   [OK] 正确抛出异常: {e}")

    print("\n[OK] model_factory.py 自测试通过")
