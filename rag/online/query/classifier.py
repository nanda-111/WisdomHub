"""
WisdomHub — Query Classifier

查询意图分类器。

支持:
- 基于规则 (关键字匹配)
- 基于 LLM (未来)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.online.schemas.retrieval import QueryType
from utils.logger import get_logger

logger = get_logger(__name__)


class QueryClassifier:
    """
    查询意图分类器。

    当前实现: 基于关键字匹配 (轻量级)
    未来实现: 基于 LLM 的分类

    用法:
        classifier = QueryClassifier()
        qtype = classifier.classify("员工请假流程是什么")
        print(qtype)  # QueryType.KNOWLEDGE
    """

    # 分类规则: (QueryType, [触发关键词])
    RULES: List[tuple] = [
        (QueryType.KNOWLEDGE, [
            "是什么", "什么是", "怎么", "如何", "怎样", "为何", "为什么",
            "what is", "how to", "explain", "describe", "tell me about",
            "规定", "流程", "制度", "政策", "规则", "方法", "步骤", "指南",
            "说明", "介绍", "定义", "概念", "原理",
        ]),
        (QueryType.DATABASE, [
            "查询", "统计", "汇总", "报表", "分析", "计算", "导出",
            "query", "select", "count", "sum", "average", "report", "export",
            "多少个", "多少条", "什么时候", "哪一天",
        ]),
        (QueryType.VISION, [
            "图片", "图表", "图中", "看图", "这个图", "图像",
            "image", "picture", "chart", "diagram", "figure", "photo",
        ]),
        (QueryType.TOOL, [
            "发送", "通知", "提醒", "创建", "修改", "删除", "更新",
            "send", "notify", "create", "update", "delete",
        ]),
    ]

    def __init__(self, config: Optional[Any] = None):
        self.config = config

    def classify(self, query: str) -> QueryType:
        """
        分类查询意图。

        Args:
            query: 查询文本

        Returns:
            QueryType
        """
        query_lower = query.lower()

        for qtype, keywords in self.RULES:
            for kw in keywords:
                if kw in query_lower:
                    return qtype

        return QueryType.GENERAL

    def classify_with_confidence(self, query: str) -> Dict[str, Any]:
        """
        带置信度的分类。

        Args:
            query: 查询文本

        Returns:
            {"type": QueryType, "confidence": float, "scores": {...}}
        """
        query_lower = query.lower()
        scores: Dict[QueryType, int] = {t: 0 for t in QueryType}

        for qtype, keywords in self.RULES:
            for kw in keywords:
                if kw in query_lower:
                    scores[qtype] += 1

        total = sum(scores.values())
        if total == 0:
            return {
                "type": QueryType.GENERAL,
                "confidence": 0.5,
                "scores": {k.value: v for k, v in scores.items()},
            }

        best_type = max(scores, key=scores.get)  # type: ignore[arg-type]
        confidence = scores[best_type] / total

        return {
            "type": best_type,
            "confidence": round(confidence, 3),
            "scores": {k.value: v for k, v in scores.items()},
        }
