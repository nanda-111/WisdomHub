"""
WisdomHub — model interfaces 包
"""

from models.interfaces.base_model import BaseLLMProvider
from models.interfaces.model_response import ModelResponse

__all__ = ["BaseLLMProvider", "ModelResponse"]
