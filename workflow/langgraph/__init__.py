"""
WisdomHub — Native LangGraph Integration

真正的 LangGraph StateGraph 接入层。
支持 compile() / invoke() / stream()。
"""
from workflow.langgraph.native_graph import NativeLangGraph, build_mdoc_graph
__all__ = ["NativeLangGraph", "build_mdoc_graph"]
