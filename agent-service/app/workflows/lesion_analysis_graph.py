"""LangGraph StateGraph implementing dynamic Gemini tool-calling orchestration."""

from __future__ import annotations

import logging
import time
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from app.agents.orchestrator import (
    bind_orchestrator_tools,
    classify_gemini_error,
    invoke_model_with_retry,
)
from app.agents.prompts import ORCHESTRATOR_SYSTEM_PROMPT, SYSTEM_PROMPT_VERSION
from app.agents.runtime_context import AGENT_EDUCATIONAL_DISCLAIMER, AgentRuntimeContext
from app.schemas.agent import (
    AgentAnalyzeResponseData,
    ComparisonResultSchema,
    FinalReportSchema,
    HistoryResultSchema,
    SafetyValidationSchema,
    ToolExecutionRecord,
)
from app.tools.agent_tools import (
    REGISTERED_TOOL_NAMES,
    build_agent_tools,
    build_deterministic_report,
    run_deterministic_safety_validation,
)
from app.tools.image_exceptions import ImageProcessingError
from app.workflows.state import AgentWorkflowState

logger = logging.getLogger("agent_service.workflow")


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return " ".join(parts).strip()
    return ""


MAX_TOOL_CALLS_PER_TURN = len(REGISTERED_TOOL_NAMES)


def _validate_tool_calls(ai_message: AIMessage) -> tuple[bool, str | None]:
    tool_calls = getattr(ai_message, "tool_calls", None) or []
    if len(tool_calls) > MAX_TOOL_CALLS_PER_TURN:
        return (
            False,
            f"Model exceeded the maximum of {MAX_TOOL_CALLS_PER_TURN} tool calls in a single turn.",
        )
    allowed = set(REGISTERED_TOOL_NAMES)
    seen_names: set[str] = set()
    for call in tool_calls:
        if not isinstance(call, dict):
            return False, "Model returned a malformed tool call entry."
        name = call.get("name")
        args = call.get("args")
        if not isinstance(name, str) or name not in allowed:
            return False, f"Model requested an unregistered tool: {name!r}."
        if not isinstance(args, dict):
            return False, f"Model supplied malformed arguments for tool '{name}'."
        if name in seen_names:
            return False, f"Model requested duplicate tool '{name}' within the same turn."
        seen_names.add(name)
    return True, None


def _get_ctx(config: RunnableConfig) -> AgentRuntimeContext:
    return config["configurable"]["runtime_context"]


def build_lesion_analysis_graph(model: BaseChatModel) -> Any:
    """Construct and compile the real LangGraph StateGraph for dynamic tool calling.

    Graph topology:
        START -> llm -> (tools -> llm)* -> finalize -> END

    Supports both:
    - Multi-turn dynamic tool loops: ``llm -> tools -> llm -> tools -> llm -> finalize``
    - Direct completion when no tools are needed: ``llm -> finalize``
    """
    tools = build_agent_tools()
    bound_model = bind_orchestrator_tools(model, tools)
    tool_node = ToolNode(tools, handle_tool_errors=True)

    async def llm_node(state: AgentWorkflowState, config: RunnableConfig) -> dict[str, Any]:
        ctx = _get_ctx(config)
        iteration = int(state.get("iteration_count", 0))
        max_iterations = int(state.get("max_tool_iterations", ctx.settings.agent_max_tool_iterations))
        total_gemini_ms = float(state.get("gemini_total_duration_ms", 0.0))

        messages = list(state.get("messages", []))
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=ORCHESTRATOR_SYSTEM_PROMPT), *messages]

        start = time.perf_counter()
        workflow_deadline = config.get("configurable", {}).get("workflow_deadline")
        retry_count = 0
        try:
            response, retry_count = await invoke_model_with_retry(
                bound_model,
                messages,
                config=config,
                request_id=ctx.request_id,
                per_call_timeout_seconds=ctx.settings.gemini_timeout_seconds,
                max_retries=ctx.settings.gemini_max_retries,
                base_delay_seconds=ctx.settings.gemini_retry_base_delay_seconds,
                max_delay_seconds=ctx.settings.gemini_retry_max_delay_seconds,
                workflow_deadline=workflow_deadline,
            )
        except Exception as exc:
            mapped = classify_gemini_error(exc)
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.warning(
                "Gemini invocation failed",
                extra={
                    "context": {
                        "request_id": ctx.request_id,
                        "error_code": mapped.code,
                        "duration_ms": duration_ms,
                    }
                },
            )
            return {
                "error_code": mapped.code,
                "error_message": mapped.message,
                "error_status_code": mapped.status_code,
                "gemini_total_duration_ms": round(total_gemini_ms + duration_ms, 2),
                "iteration_count": iteration + 1,
            }

        if retry_count > 0:
            logger.info(
                "Gemini invocation recovered after transient retry",
                extra={
                    "context": {
                        "request_id": ctx.request_id,
                        "iteration": iteration + 1,
                        "retry_count": retry_count,
                    }
                },
            )

        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if not isinstance(response, AIMessage):
            return {
                "error_code": "MODEL_INVALID_RESPONSE",
                "error_message": "AI model returned an unexpected response type.",
                "error_status_code": 502,
                "gemini_total_duration_ms": round(total_gemini_ms + duration_ms, 2),
                "iteration_count": iteration + 1,
            }

        tool_calls = list(getattr(response, "tool_calls", None) or [])
        text_content = _extract_text_content(response.content)

        if not tool_calls and not text_content:
            return {
                "error_code": "MODEL_EMPTY_RESPONSE",
                "error_message": "AI model returned an empty response with no tool calls.",
                "error_status_code": 502,
                "gemini_total_duration_ms": round(total_gemini_ms + duration_ms, 2),
                "iteration_count": iteration + 1,
            }

        if tool_calls:
            valid, err_msg = _validate_tool_calls(response)
            if not valid:
                return {
                    "error_code": "MODEL_MALFORMED_TOOL_CALL",
                    "error_message": err_msg or "Model produced a malformed tool call.",
                    "error_status_code": 502,
                    "gemini_total_duration_ms": round(total_gemini_ms + duration_ms, 2),
                    "iteration_count": iteration + 1,
                }
            selected_names = [call["name"] for call in tool_calls]
            if iteration >= max_iterations:
                ctx.add_missing_information(
                    f"Maximum tool iteration limit ({max_iterations}) reached before completing all requested tool calls."
                )
                return {
                    "messages": [response],
                    "max_iterations_reached": True,
                    "gemini_total_duration_ms": round(total_gemini_ms + duration_ms, 2),
                    "iteration_count": iteration + 1,
                }
            ctx.record_selected_tools(selected_names)

        return {
            "messages": [response],
            "final_narrative": text_content if not tool_calls else state.get("final_narrative"),
            "gemini_total_duration_ms": round(total_gemini_ms + duration_ms, 2),
            "iteration_count": iteration + 1,
        }

    def route_after_llm(state: AgentWorkflowState) -> Literal["tools", "finalize"]:
        if state.get("error_code"):
            return "finalize"
        if state.get("max_iterations_reached"):
            return "finalize"
        messages = state.get("messages", [])
        if not messages:
            return "finalize"
        last = messages[-1]
        if isinstance(last, AIMessage) and (getattr(last, "tool_calls", None) or []):
            return "tools"
        return "finalize"

    async def finalize_node(state: AgentWorkflowState, config: RunnableConfig) -> dict[str, Any]:
        ctx = _get_ctx(config)

        # Fatal model error propagates as a safe structured HTTP error after finalize exits.
        if state.get("error_code"):
            return {
                "completion_status": "failed",
                "final_response": None,
            }

        candidate_narrative = state.get("final_narrative")

        # Always enforce deterministic safety validation before accepting any final output.
        safety_schema: SafetyValidationSchema = run_deterministic_safety_validation(
            ctx,
            candidate_summary=candidate_narrative,
        )
        ctx.safety_validation = safety_schema.model_dump()

        # Always ensure a deterministic structured report is assembled from actual tool outputs.
        if ctx.final_report is not None and safety_schema.passed:
            report_schema = FinalReportSchema.model_validate(ctx.final_report)
        else:
            report_schema = build_deterministic_report(
                ctx,
                narrative_summary=candidate_narrative if safety_schema.passed else None,
            )
            ctx.final_report = report_schema.model_dump()

        # Never allow unsafe model narrative or stale poor-quality results into final response.
        final_summary = report_schema.educational_summary
        if (
            candidate_narrative
            and safety_schema.passed
            and not safety_schema.rejected_claims
        ):
            final_summary = candidate_narrative

        safe_visual_features = None if ctx.quality_blocked else ctx.visual_features
        safe_comparison = (
            ComparisonResultSchema.model_validate(ctx.lesion_comparison)
            if ctx.lesion_comparison is not None
            else None
        )

        if state.get("max_iterations_reached"):
            completion_status = "incomplete_max_iterations"
        elif ctx.quality_blocked:
            completion_status = "quality_insufficient"
        elif not safety_schema.passed or safety_schema.warnings or ctx.tool_errors:
            completion_status = "completed_with_warnings"
        else:
            completion_status = "completed"

        combined_warnings = list(dict.fromkeys(ctx.warnings + safety_schema.warnings))
        combined_missing = list(
            dict.fromkeys(ctx.missing_information + safety_schema.missing_information)
        )

        response_data = AgentAnalyzeResponseData(
            request_id=ctx.request_id,
            completion_status=completion_status,  # type: ignore[arg-type]
            agent_summary=final_summary,
            prompt_version=SYSTEM_PROMPT_VERSION,
            tools_selected=list(ctx.tools_selected),
            tools_executed=list(ctx.tools_executed),
            tool_execution_history=[
                ToolExecutionRecord.model_validate(entry) for entry in ctx.tool_execution_history
            ],
            image_quality=ctx.image_quality,
            image_preprocessing=ctx.image_preprocessing,
            visual_features=safe_visual_features,
            historical_records=(
                HistoryResultSchema.model_validate(ctx.historical_records)
                if ctx.historical_records is not None
                else None
            ),
            lesion_comparison=safe_comparison,
            safety_validation=safety_schema,
            final_report=report_schema,
            missing_information=combined_missing,
            warnings=combined_warnings,
            iterations=int(state.get("iteration_count", 0)),
            disclaimer=AGENT_EDUCATIONAL_DISCLAIMER,
        )
        return {
            "completion_status": completion_status,
            "final_response": response_data.model_dump(),
        }

    graph = StateGraph(AgentWorkflowState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route_after_llm, {"tools": "tools", "finalize": "finalize"})
    graph.add_edge("tools", "llm")
    graph.add_edge("finalize", END)

    return graph.compile()


def _build_initial_user_prompt(ctx: AgentRuntimeContext) -> str:
    """Build a compact, non-sensitive user message without raw image bytes or private history."""
    lines = [f"Request: {ctx.analysis_request}"]
    if ctx.analysis_context:
        safe_fields = {
            k: v
            for k, v in ctx.analysis_context.items()
            if v is not None
            and v != ""
            and not k.endswith("user_id")
            and "image_bytes" not in k
        }
        if safe_fields:
            lines.append(f"Context: {safe_fields}")
    lines.append(
        f"Image attached in request-scoped runtime (filename extension: "
        f"{ctx.filename or 'unspecified'}, bytes: {len(ctx.raw_image_bytes)})."
    )
    lines.append(
        f"Authenticated user present for history lookup: {bool(ctx.authenticated_user_id)}."
    )
    return "\n".join(lines)


async def run_lesion_analysis_workflow(
    *,
    graph: Any,
    ctx: AgentRuntimeContext,
) -> AgentAnalyzeResponseData:
    """Execute the compiled LangGraph workflow for a single isolated request."""
    initial_state: AgentWorkflowState = {
        "messages": [
            SystemMessage(content=ORCHESTRATOR_SYSTEM_PROMPT),
            HumanMessage(content=_build_initial_user_prompt(ctx)),
        ],
        "request_id": ctx.request_id,
        "analysis_request": ctx.analysis_request,
        "analysis_context": dict(ctx.analysis_context),
        "authenticated_user_present": bool(ctx.authenticated_user_id),
        "iteration_count": 0,
        "max_tool_iterations": ctx.settings.agent_max_tool_iterations,
        "max_iterations_reached": False,
        "gemini_total_duration_ms": 0.0,
        "error_code": None,
        "error_message": None,
        "error_status_code": None,
        "final_narrative": None,
        "final_response": None,
        "completion_status": "in_progress",
    }
    budget_seconds = float(ctx.settings.agent_request_timeout_seconds)
    safety_margin = 0.5 if budget_seconds >= 5.0 else 0.0
    workflow_deadline = time.monotonic() + max(0.1, budget_seconds - safety_margin)
    run_config: RunnableConfig = {
        "recursion_limit": ctx.settings.agent_recursion_limit,
        "configurable": {
            "runtime_context": ctx,
            "workflow_deadline": workflow_deadline,
        },
    }

    try:
        final_state = await graph.ainvoke(initial_state, config=run_config)
    except GraphRecursionError as exc:
        logger.warning(
            "Agent workflow exceeded recursion limit",
            extra={"context": {"request_id": ctx.request_id}},
        )
        raise ImageProcessingError(
            code="AGENT_RECURSION_LIMIT",
            message="The AI orchestration workflow exceeded the maximum allowed recursion depth.",
            status_code=504,
        ) from exc

    if final_state.get("error_code"):
        raise ImageProcessingError(
            code=str(final_state["error_code"]),
            message=str(final_state.get("error_message") or "AI orchestration failed."),
            status_code=int(final_state.get("error_status_code") or 502),
        )

    payload = final_state.get("final_response")
    if not isinstance(payload, dict):
        raise ImageProcessingError(
            code="AGENT_EXECUTION_FAILED",
            message="AI orchestration completed without producing a structured response.",
            status_code=500,
        )

    logger.info(
        "Agent workflow completed",
        extra={
            "context": {
                "request_id": ctx.request_id,
                "completion_status": payload.get("completion_status"),
                "tools_selected": payload.get("tools_selected"),
                "tools_executed": payload.get("tools_executed"),
                "iterations": payload.get("iterations"),
                "gemini_total_duration_ms": final_state.get("gemini_total_duration_ms"),
            }
        },
    )
    return AgentAnalyzeResponseData.model_validate(payload)
