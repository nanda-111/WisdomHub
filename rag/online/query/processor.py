"""
WisdomHub — Query Processor

查询预处理和分类。

职责:
1. 查询清洗 (去除多余字符/无意义内容)
2. 查询分类 (knowledge/database/vision/general)
3. 生成标准 QueryRequest 对象

不负责:
- 查询改写 (交给 QueryRewriteService)
- Embedding (交给 EmbeddingService)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.online.schemas.retrieval import RetrievalRequest, QueryType
from utils.logger import get_logger

logger = get_logger(__name__)


class QueryProcessor:
    """
    查询处理器。

    处理管道:
        Raw Query → Clean → Classify → RetrievalRequest

    用法:
        processor = QueryProcessor()
        request = processor.process("  员工请假怎么办？？  ")
        print(request.query_type)  # KNOWLEDGE
        print(request.query)       # "员工请假怎么办"
    """

    # 查询类型关键字映射
    TYPE_KEYWORDS = {
        QueryType.KNOWLEDGE: [
            "是什么", "怎么", "如何", "什么是", "介绍", "说明", "解释",
            "what is", "how to", "explain", "describe", "tell me about",
            "规定", "流程", "制度", "政策", "规则", "方法", "步骤",
        ],
        QueryType.DATABASE: [
            "查询", "统计", "汇总", "报表", "分析", "计算",
            "query", "select", "count", "sum", "average", "report",
            "多少个", "多少条", "汇总一下",
        ],
        QueryType.VISION: [
            "图片", "图表", "图中", "这个图", "看图",
            "image", "picture", "chart", "diagram", "figure",
        ],
    }

    def __init__(
        self,
        min_query_length: int = 2,
        max_query_length: int = 2000,
        remove_special_chars: bool = True,
        config: Optional[Any] = None,
    ):
        """
        Args:
            min_query_length:     最小查询长度
            max_query_length:     最大查询长度 (截断)
            remove_special_chars: 是否移除特殊字符
            config:               额外配置
        """
        self.min_query_length = min_query_length
        self.max_query_length = max_query_length
        self.remove_special_chars = remove_special_chars

    # ---- 核心接口 ----

    def process(
        self,
        query: str,
        user_id: str = "",
        knowledge_base_id: str = "",
        **kwargs,
    ) -> RetrievalRequest:
        """
        处理用户查询。

        Args:
            query:              用户原始查询
            user_id:            用户 ID
            knowledge_base_id:  知识库 ID
            **kwargs:           扩展参数

        Returns:
            RetrievalRequest (含清洗后的 query + query_type)
        """
        # Step 1: 清洗
        cleaned = self.clean(query)
        if not cleaned:
            return RetrievalRequest(
                query=query,
                query_type=QueryType.GENERAL,
                user_id=user_id,
                knowledge_base_id=knowledge_base_id,
            )

        # Step 2: 分类
        query_type = self.classify(cleaned)

        logger.info(
            "QueryProcessor: type=%s query='%s'", query_type.value, cleaned[:60],
        )

        return RetrievalRequest(
            query=cleaned,
            query_type=query_type,
            user_id=user_id,
            knowledge_base_id=knowledge_base_id,
            metadata=kwargs,
        )

    # ---- 清洗 ----

    def clean(self, query: str) -> str:
        """
        清洗查询文本。

        处理:
        - 去除首尾空白
        - 压缩连续标点 (??? → ?)
        - 去除无意义前后缀
        - 长度截断

        Args:
            query: 原始查询

        Returns:
            清洗后的查询
        """
        if not query or not query.strip():
            return ""

        cleaned = query.strip()

        # 压缩连续重复标点 (2个及以上)
        cleaned = re.sub(r'([?!？！。])\1{1,}', r'\1', cleaned)

        # 去除纯标点/表情查询
        if self.remove_special_chars:
            # 保留中英文、数字、空格、基本标点
            alpha_num = re.findall(r'[\w一-鿿]', cleaned)
            if len(alpha_num) < self.min_query_length:
                return ""

        # 长度截断
        if len(cleaned) > self.max_query_length:
            cleaned = cleaned[:self.max_query_length]

        return cleaned

    # ---- 分类 ----

    def classify(self, query: str) -> QueryType:
        """
        基于关键字的查询分类。

        优先级: Knowledge > Database > Vision > General

        Args:
            query: 清洗后的查询

        Returns:
            QueryType
        """
        query_lower = query.lower()

        # 按优先级匹配
        for query_type in [QueryType.KNOWLEDGE, QueryType.DATABASE, QueryType.VISION]:
            keywords = self.TYPE_KEYWORDS.get(query_type, [])
            for kw in keywords:
                if kw in query_lower:
                    return query_type

        return QueryType.GENERAL

    # ---- 工具方法 ----

    @staticmethod
    def extract_keywords(query: str, max_keywords: int = 5) -> list:
        """
        提取查询关键词 (简单实现)。

        Args:
            query:         查询文本
            max_keywords:  最大关键词数

        Returns:
            关键词列表
        """
        # 按常见分隔符分词
        words = re.split(r'[，。！？；、\s,\.!\?;]+', query)
        # 过滤短词
        meaningful = [w for w in words if len(w) >= 2]
        return meaningful[:max_keywords]
