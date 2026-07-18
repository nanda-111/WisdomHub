"""
WisdomHub — Query Rewrite Service

查询改写服务。将用户原始查询改写为多个检索友好的查询变体。

策略:
- 规则模式: 基于模板的改写 (无依赖)
- LLM 模式: 基于大模型的改写 (需注入 model_provider)

不使用具体模型绑定。

用法:
    # 规则模式
    service = QueryRewriteService(mode="rule")
    queries = service.rewrite("员工请假怎么办？")
    # → ["员工请假流程", "请假审批规则", "假期管理制度", "请假申请步骤"]

    # LLM 模式
    service = QueryRewriteService(mode="llm", model_provider=openai_provider)
    queries = service.rewrite("员工请假怎么办？")
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class QueryRewriteService:
    """
    查询改写服务。

    支持两种模式:
    - "rule": 基于模板和关键字的规则改写
    - "llm":  基于大模型的语义改写 (需要 model_provider)

    设计原则:
    - 不绑定具体模型
    - 规则模式零依赖可用
    - 输出统一的改写查询列表

    用法:
        service = QueryRewriteService(mode="rule")
        rewritten = service.rewrite("员工请假怎么办？")
        for q in rewritten:
            print(f"  → {q}")
    """

    # 规则模板: 意图模式 → 改写模板
    RULE_TEMPLATES = [
        # (触发模式, [改写变体])
        (r"怎么.*办", ["{topic}流程", "{topic}规则", "{topic}制度", "{topic}方法"]),
        (r"如何.*做", ["{topic}步骤", "{topic}指南", "{topic}操作方法"]),
        (r"是什么", ["{topic}定义", "{topic}概念", "{topic}说明"]),
        (r"有哪些", ["{topic}列表", "{topic}分类", "{topic}汇总"]),
    ]

    # LLM 改写提示词
    REWRITE_PROMPT = """You are a query rewriting assistant. Your task is to rewrite the user's query into multiple search-friendly queries that would improve retrieval results.

Original Query: {query}

Rules:
1. Generate 3-5 rephrased versions of the original query
2. Include variations with different wording and perspectives
3. Include both broad and specific versions
4. Keep each query concise (under 100 characters)
5. Return ONLY a JSON array of strings, no other text

Example:
Input: "员工请假怎么办？"
Output: ["员工请假流程", "请假审批规则和流程", "假期管理制度", "请假申请步骤", "员工休假规定"]"""

    def __init__(
        self,
        mode: str = "rule",
        model_provider: Optional[Any] = None,
        max_rewrites: int = 5,
        config: Optional[Any] = None,
    ):
        """
        Args:
            mode:            改写模式 ("rule" | "llm")
            model_provider:  LLM Provider (仅 LLM 模式需要)
            max_rewrites:    最大改写数量
            config:          额外配置
        """
        if mode not in ("rule", "llm"):
            raise ValueError(f"不支持的改写模式: {mode}。可选: rule, llm")

        self.mode = mode
        self.model_provider = model_provider
        self.max_rewrites = max_rewrites

    # ---- 核心接口 ----

    def rewrite(self, query: str, **kwargs) -> List[str]:
        """
        改写查询。

        Args:
            query:   原始查询
            **kwargs:
                topic: 提取的主题词 (规则模式)

        Returns:
            改写后的查询列表 (含去重)
        """
        if not query or not query.strip():
            return []

        logger.info("QueryRewrite: mode=%s query='%s'", self.mode, query[:60])

        if self.mode == "llm" and self.model_provider:
            rewrites = self._llm_rewrite(query)
        else:
            rewrites = self._rule_rewrite(query, **kwargs)

        # 去重 (保留顺序)
        seen = set()
        unique = []
        for q in rewrites:
            key = q.strip().lower()
            if key and key != query.strip().lower() and key not in seen:
                unique.append(q.strip())
                seen.add(key)
                if len(unique) >= self.max_rewrites:
                    break

        logger.info("QueryRewrite: 生成 %d 个变体", len(unique))
        return unique

    # ---- 规则模式 ----

    def _rule_rewrite(self, query: str, **kwargs) -> List[str]:
        """基于规则的查询改写"""
        topic = kwargs.get("topic") or self._extract_topic(query)
        rewrites = []

        for pattern, templates in self.RULE_TEMPLATES:
            if re.search(pattern, query):
                for tpl in templates:
                    rewrites.append(tpl.format(topic=topic))

        # 如果没有匹配规则，生成通用变体
        if not rewrites:
            rewrites = [
                f"{topic}相关",
                f"{topic}详细信息",
                f"关于{topic}的说明",
            ]

        return rewrites[:self.max_rewrites]

    # ---- LLM 模式 ----

    def _llm_rewrite(self, query: str) -> List[str]:
        """基于 LLM 的查询改写"""
        if not self.model_provider:
            logger.warning("LLM 模式未配置 model_provider，回退到规则模式")
            return self._rule_rewrite(query)

        try:
            prompt = self.REWRITE_PROMPT.format(query=query)
            messages = [{"role": "user", "content": prompt}]
            response = self.model_provider.generate(messages)

            # 提取 JSON 数组
            from utils.json_utils import extract_json_content
            result = extract_json_content(response.content, default=[])

            if isinstance(result, list):
                return [str(item) for item in result if item]
            if isinstance(result, dict):
                return [str(v) for v in result.values() if v]

            # Fallback: 按行分割
            lines = [l.strip("- ").strip() for l in response.content.split("\n") if l.strip()]
            return lines[:self.max_rewrites]

        except Exception as e:
            logger.error("LLM 改写失败: %s", e)
            return self._rule_rewrite(query)

    # ---- 工具方法 ----

    @staticmethod
    def _extract_topic(query: str) -> str:
        """
        从查询中提取核心主题词。

        简单实现: 去除疑问词/语气词，返回剩余部分。

        Args:
            query: 原始查询

        Returns:
            主题词
        """
        # 常见疑问模式
        patterns = [
            r'^(什么(是|叫)|怎么|如何|怎样|为何|为什么|请问|请告诉我|帮我|帮我查)',
            r'[？?！!。.]$',
            r'(怎么办|是什么|怎么做|如何做|什么意思)$',
        ]

        topic = query
        for pattern in patterns:
            topic = re.sub(pattern, '', topic)

        topic = topic.strip()
        return topic if len(topic) >= 2 else query
