"""
WisdomHub — Eval Service

职责: 模型评估（正确性/相关性/准确性）

不放入 Agent — 评估是独立的业务服务。
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import get_logger

logger = get_logger(__name__)


class EvalService:
    """
    评估服务 — 使用 LLM 评估答案质量。

    对应旧代码: agents/base_agent.py: eval() + eval_dataset()
    但不再混入 Agent 类。

    用法:
        service = EvalService(model_provider=openai_provider)
        result = await service.evaluate(
            question="What is X?",
            answer="X is Y",
            ground_truth="X is Y",
        )
        print(result["binary_correctness"])
    """

    EVAL_PROMPT = (
        "Question: {question}\n"
        "Predicted Answer: {answer}\n"
        "Ground Truth Answer: {gt}\n\n"
        "Please evaluate if the predicted answer is correct compared to the ground truth.\n"
        "Score the answer on:\n"
        "Binary correctness (0-1): 1 if the answer is correct, 0 if it is incorrect\n\n"
        'Return only a string with these scores in a dictionary and can be parsed by json.loads, '
        'e.g. {{"binary_correctness": 1}}'
    )

    def __init__(self, model_provider=None):
        """
        Args:
            model_provider: BaseLLMProvider 实例 (用于评估)
        """
        self.model = model_provider

    async def evaluate(
        self,
        question: str,
        answer: str,
        ground_truth: str,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        评估单个答案。

        Args:
            question:     原始问题
            answer:       模型生成的答案
            ground_truth: 标准答案
            **kwargs:     覆盖 eval_prompt

        Returns:
            {"binary_correctness": int, "raw_response": str}
        """
        prompt = kwargs.get("eval_prompt", self.EVAL_PROMPT)
        filled = prompt.format(question=question, answer=answer, gt=ground_truth)

        if self.model is None:
            logger.warning("EvalService: 未配置 model_provider，无法评估")
            return {"binary_correctness": 0, "error": "No model provider configured"}

        try:
            messages = [{"role": "user", "content": filled}]
            response = self.model.generate(messages)

            # 提取 JSON 中的 binary_correctness
            from utils.json_utils import extract_json_content
            metrics = extract_json_content(response.content, default={})

            return {
                "binary_correctness": int(metrics.get("binary_correctness", 0)),
                "raw_response": response.content,
                "model": response.model_name,
            }

        except Exception as e:
            logger.error("EvalService 失败: %s", e)
            return {"binary_correctness": 0, "error": str(e)}

    async def evaluate_batch(
        self,
        samples: List[Dict[str, str]],
        **kwargs,
    ) -> Dict[str, Any]:
        """
        批量评估。

        Args:
            samples: [{"question": ..., "answer": ..., "gt": ...}, ...]
            **kwargs: 传递给 evaluate()

        Returns:
            {"average_correctness": float, "total": int, "results": list}
        """
        results = []
        correct_count = 0

        for sample in samples:
            result = await self.evaluate(
                question=sample.get("question", ""),
                answer=sample.get("answer", ""),
                ground_truth=sample.get("gt", ""),
                **kwargs,
            )
            results.append(result)
            if result.get("binary_correctness", 0) == 1:
                correct_count += 1

        avg = correct_count / len(samples) if samples else 0.0

        return {
            "average_correctness": round(avg, 3),
            "total": len(samples),
            "correct": correct_count,
            "results": results,
        }
