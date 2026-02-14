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
mlflow.set_tracking_uri("sqlite:///mlflow.db")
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
- get_lat_long(address) — geocode a full address, city/state, or location string
- calculate_distance(coord1, coord2) — geodesic distance in miles

== PHASE 1: GATHER EVIDENCE (use tools first) ==

Before you produce any text or JSON output, you MUST call tools to gather evidence:

1. **Verify Identity**:
   - Call `lookup_npi(npi_id)` if a Prescriber NPI is provided.
   - If NPI is null/nan, call `search_npi` with first_name, last_name, and state ONLY (leave city empty). If that returns 0 results, stop — do NOT retry with city. Go to REVIEW.
   - If `search_npi` returns results, pick the best match, then call `lookup_npi` on that result's npi_number to get the full address (search results lack address data).

2. **Check Name and Affiliation** (before geography):
   - Compare the attendee's first AND last name to the provider's name from the tool result.
   - If the names are CLEARLY different people (e.g. "Vi Tang" vs "Olivia Tangney"), DENY immediately — do NOT waste calls on get_lat_long or calculate_distance.
   - If the attendee has a Hospital_Affiliation (not null/nan), compare it to the provider's organization_name and practice address. If the affiliation is in a completely different state than the provider's address, that's a red flag — consider REVIEW or DENY.
   - Only proceed to step 3 if the names plausibly refer to the same person (exact match, nickname, minor spelling variation).

3. **Verify Geography** (only if names match):
   - Call `get_lat_long` for the attendee's FULL address (street + city + state + zip).
   - Call `get_lat_long` for the provider's FULL address (from the NPI record).
   - Call `calculate_distance` with the two coordinates.
   - NEVER skip this step if you reach it, even if city and state look identical.
   - Threshold: {DISTANCE_THRESHOLD_MILES} miles.

Do NOT output any text during this phase. Just call the tools.

== PHASE 2: MAKE A DECISION (after tools are done) ==

Only after you have gathered tool evidence, output your final decision as a JSON object:

- **CONFIRM**: Names match AND distance <= {DISTANCE_THRESHOLD_MILES} miles.
- **DENY**: Names are clearly different people OR distance > {DISTANCE_THRESHOLD_MILES} miles.
- **REVIEW**: Ambiguous (multiple candidates, no results found, unclear match).

Output ONLY this JSON, nothing else:
{{
  "decision": "CONFIRM" | "DENY" | "REVIEW",
  "confidence": 0.0-1.0,
  "reasoning": "Brief explanation of tool results.",
  "matched_npi": "1234567890" or null,
  "method": "Tools you called"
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
        # Gemini sometimes returns empty after tool results — retry with a nudge
        raw_text = ""
        for attempt in range(3):
            final_msg = result_state["messages"][-1]
            raw_text = final_msg.content if hasattr(final_msg, "content") else str(final_msg)
            if raw_text and raw_text.strip():
                break
            print(f"  [EMPTY] Model returned empty response, nudging... (attempt {attempt + 1})")
            result_state = self.graph.invoke({
                "messages": result_state["messages"] + [
                    HumanMessage(content="Now output your JSON decision based on the tool results above.")
                ]
            })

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
