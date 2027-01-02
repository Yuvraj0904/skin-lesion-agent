"""Separate, closed-vocabulary graph. Gemini cannot add observations or change scores."""
import asyncio
import json
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langchain_core.tools import tool
from app.agents.orchestrator import create_gemini_chat_model
from app.schemas.ml import Scores


class State(TypedDict, total=False):
    result: Scores
    values: dict[str, float]
    basis: str
    plan: str
    explanation: str | None


@tool
def verified_model_scores(result: Scores) -> dict:
    """Extract the verified score vector without image or record identifiers."""
    return {"values": (result.calibrated or result.raw).model_dump(),
            "basis": "calibrated" if result.calibrated else "raw"}


def evidence(state):
    # Only the server supplies this input. The external planner cannot invoke the tool.
    return verified_model_scores.invoke({"result": state["result"]})


def render(state):
    # Only exact, true ranked statements are allowed through. No generated prose is relayed.
    values = state["values"]
    first, second = sorted(values, key=values.get, reverse=True)[:2]
    allowed = {f"lead {first}", f"compare {first} {second}"}
    if state["plan"] not in allowed or values[first] == values[second]:
        return {"explanation": None}
    text = f"The highest {state['basis']} model score is {first} ({values[first]:.2%})."
    if state["plan"].startswith("compare"):
        text += f" The next score is {second} ({values[second]:.2%})."
    return {"explanation": text + " These scores do not establish a diagnosis."}


async def explain(result, settings):
    if not settings.ml_gemini_explanations or not settings.is_gemini_configured:
        return None

    async def plan(state):
        prompt = ("Choose a concise explanation of these verified model scores. Return only "
                  "'lead CODE' for the highest score or 'compare CODE CODE' for the two highest "
                  "scores in descending order if a comparison is useful. No clinical claims. "
                  + json.dumps(state["values"]))
        answer = await create_gemini_chat_model(settings).ainvoke(prompt)
        return {"plan": answer.text.strip()}

    graph = StateGraph(State)
    graph.add_sequence([evidence, plan, render])
    graph.add_edge(START, "evidence")
    graph.add_edge("render", END)
    try:
        response = await asyncio.wait_for(graph.compile().ainvoke({"result": result}), timeout=6)
        return response["explanation"]
    except Exception:
        # An optional explanation must never block access to a validated inference.
        return None
