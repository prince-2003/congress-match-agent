"""
agent.py — NPI Reconciliation Agent (LangGraph)

Uses a compiled LangGraph StateGraph to handle tool calling automatically.
No manual loop — the graph cycles chatbot ⇄ tools until the model is done.
"""

import json
import textwrap
from typing import Dict

from langchain_core.messages import HumanMessage, SystemMessage
import mlflow

from src.graph_agent import graph

# ---------------------------------------------------------------------------
# MLflow configuration
# ---------------------------------------------------------------------------
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("npi_reconciliation")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DISTANCE_THRESHOLD_MILES = 20.0

SYSTEM_PROMPT = textwrap.dedent(f"""\
You are an expert NPI (National Provider Identifier) reconciliation agent.
Your job is to determine whether a conference attendee matches a provider in the CMS NPI Registry.

You have access to these tools:
- lookup_npi(npi_id) — look up an NPI record by number
- search_npi(first_name, last_name, city, state) — search the NPI registry
- get_lat_long(address) -- geocode a full address, city/state, or location string
- calculate_distance(coord1, coord2) — geodesic distance in miles

MANDATORY RULES:

1. **Verify the Identity**: 
   - Use `lookup_npi` if you have an ID, or `search_npi` to find candidates.
   - If `search_npi` returns the provider, use that record directly. Do NOT call `lookup_npi` on a result you just found.

2. **Verify Geography**:
   - If the attendee's city/state is an **EXACT text match** to the provider's city/state (case-insensitive), you may skip `calculate_distance` and assume 0 miles.
   - Otherwise, you MUST call `get_lat_long` for both locations and then `calculate_distance`.
   - Threshold: {DISTANCE_THRESHOLD_MILES} miles.

3. **Make a Decision**:
   - **CONFIRM**: Names match AND (Distance <= {DISTANCE_THRESHOLD_MILES} miles OR Exact Address Match).
   - **DENY**: Names are clearly different people.
   - **REVIEW**: Ambiguous cases (multiple search results, name similar but distance far).

FINAL ANSWER FORMAT:
After calling all required tools, respond with ONLY a JSON object:
{{
  "decision": "CONFIRM" | "DENY" | "REVIEW",
  "confidence": 0.0-1.0,
  "reasoning": "Brief explanation.",
  "matched_npi": "1234567890" or null,
  "method": "Tools used"
}}
""")


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
class NpiAgent:
    def __init__(self) -> None:
        self.graph = graph

    @staticmethod
    def _build_user_prompt(row: dict) -> str:
        return (
            "Reconcile this conference attendee against the NPI Registry.\n\n"
            "CONFERENCE ATTENDEE DATA:\n"
            f"  First Name: {row.get('First_Name')}\n"
            f"  Last Name: {row.get('Last_name')}\n"
            f"  Hospital Affiliation: {row.get('Hospital_Affiliation')}\n"
            f"  City: {row.get('City')}\n"
            f"  State: {row.get('State')}\n"
            f"  Zip Code: {row.get('Zip_Code')}\n\n"
            "PRE-MATCHED NPI DATA (fuzzy match -- may be incorrect):\n"
            f"  Prescriber NPI: {row.get('PRESCRIBER_NPI')}\n"
            f"  Full Name: {row.get('FULL_NAME')}\n"
            f"  Primary City: {row.get('PRIMARY_CITY')}\n"
            f"  Primary State: {row.get('PRIMARY_STATE')}\n"
            f"  Primary Zip: {row.get('Primary_Zip')}\n\n"
            "Verify using your tools."
        )

    @staticmethod
    def _parse_json(raw_text: str) -> dict:
        text = raw_text.strip()
        if text.startswith("```"):
            if "\n" in text:
                text = text.split("\n", 1)[1]
            if "```" in text:
                text = text.rsplit("```", 1)[0].strip()
        return json.loads(text)

    @mlflow.trace(name="process_record")
    def process_record(self, row: dict) -> dict:
        print(f"\n{'='*70}")
        print(f"Processing: {row.get('First_Name')} {row.get('Last_name')}")
        print(f"{'='*70}")

        user_prompt = self._build_user_prompt(row)

        # Invoke the LangGraph — it loops chatbot ⇄ tools automatically
        result_state = self.graph.invoke({
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        })

        # Extract the final AI message text
        final_msg = result_state["messages"][-1]
        raw_text = final_msg.content if hasattr(final_msg, "content") else str(final_msg)
        print(f"  [FINAL] {raw_text[:300]}")

        try:
            result = self._parse_json(raw_text)
            result["key"] = row.get("KEY", "")
            print(f"  [DECISION] {result.get('decision')} "
                  f"(confidence={result.get('confidence')})")
            return result
        except (json.JSONDecodeError, Exception) as e:
            print(f"  [PARSE ERROR] {e}")
            return {
                "decision": "REVIEW",
                "confidence": 0.0,
                "reasoning": f"Parse error: {e}",
                "matched_npi": None,
                "method": "parse_error",
                "key": row.get("KEY", ""),
            }