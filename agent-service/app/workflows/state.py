"""Typed LangGraph workflow state schema for Phase 4 orchestration."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentWorkflowState(TypedDict, total=False):
    """LangGraph state carrying conversation messages and lightweight structured metadata.

    Raw image byte arrays and private user records are NEVER stored in ``messages``.
    They live exclusively inside the request-scoped ``AgentRuntimeContext`` injected
    via ``RunnableConfig['configurable']['runtime_context']``.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    request_id: str
    analysis_request: str
    analysis_context: dict[str, Any]
    authenticated_user_present: bool
    image_metadata: dict[str, Any]
    iteration_count: int
    max_tool_iterations: int
    max_iterations_reached: bool
    gemini_total_duration_ms: float
    error_code: str | None
    error_message: str | None
    error_status_code: int | None
    final_narrative: str | None
    final_response: dict[str, Any] | None
    completion_status: str
