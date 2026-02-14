"""
graph_agent.py — LangGraph StateGraph for NPI Reconciliation.

Defines a chatbot ⇄ tools loop using LangGraph's prebuilt ToolNode.
The graph handles tool dispatch automatically — no manual loop needed.
"""

import os
from typing import Annotated

from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

from src.tools import (
    calculate_distance as _calculate_distance,
    get_lat_long as _get_lat_long,
    lookup_npi as _lookup_npi,
    search_npi as _search_npi,
)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ---------------------------------------------------------------------------
# LangChain @tool wrappers (ToolNode requires these)
# ---------------------------------------------------------------------------

@tool
def lookup_npi(npi_id: str) -> dict:
    """Look up an NPI record by its number from the CMS Registry."""
    print(f"  [TOOL] lookup_npi({npi_id})")
    result = _lookup_npi(npi_id)
    if result is None:
        return {"error": "NPI not found"}
    return {k: v for k, v in result.items() if k != "_raw"}


@tool
def search_npi(
    first_name: str = "",
    last_name: str = "",
    city: str = "",
    state: str = "",
) -> list:
    """Search the CMS NPI Registry by name, city, and/or state."""
    print(f"  [TOOL] search_npi(first={first_name}, last={last_name}, city={city}, state={state})")
    results = _search_npi(first_name or None, last_name or None, city or None, state or None)
    clean = [{k: v for k, v in r.items() if k != "_raw"} for r in results]
    print(f"  [RESULT] {len(clean)} result(s)")
    return clean


@tool
def get_lat_long(address: str) -> list:
    """Geocode a full address or location string and return [latitude, longitude]."""
    print(f"  [TOOL] get_lat_long('{address}')")
    lat, lng = _get_lat_long(address)
    print(f"  [RESULT] [{lat}, {lng}]")
    return [lat, lng]


@tool
def calculate_distance(coord1: list[float], coord2: list[float]) -> float:
    """Calculate the geodesic distance in miles between two [lat, lng] coordinates."""
    print(f"  [TOOL] calculate_distance({coord1}, {coord2})")
    dist = _calculate_distance(tuple(coord1), tuple(coord2))
    print(f"  [RESULT] {dist:.2f} miles")
    return dist


# Collect all tools
tools = [lookup_npi, search_npi, get_lat_long, calculate_distance]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.environ.get("GOOGLE_API_KEY", ""),
    temperature=0.1,
).bind_tools(tools)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def chatbot(state: AgentState):
    return {"messages": [llm.invoke(state["messages"])]}


tool_node = ToolNode(tools=tools)


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
builder = StateGraph(AgentState)

builder.add_node("chatbot", chatbot)
builder.add_node("tools", tool_node)

builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")

graph = builder.compile()
