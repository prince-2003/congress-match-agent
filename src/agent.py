"""
agent.py — NPI Reconciliation Agent with Enforced Tool Usage

LLM-first agentic pipeline: Gemini orchestrates tool calls with validation.
Fixed: Removed infinite loop by switching to AUTO mode and optimizing prompt.
"""

import json
import os
import textwrap
import time
from typing import Any, Dict, List, Set

from google import genai
from google.genai import types
import mlflow

# Import raw tool implementations
from src.tools import (
    calculate_distance as _calculate_distance,
    get_lat_long as _get_lat_long,
    lookup_npi as _lookup_npi,
    search_npi as _search_npi,
)

# ---------------------------------------------------------------------------
# MLflow configuration
# ---------------------------------------------------------------------------
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("npi_reconciliation")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
GEMINI_MODEL = "gemini-2.0-flash"
DISTANCE_THRESHOLD_MILES = 20.0

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = textwrap.dedent(f"""\
You are an expert NPI (National Provider Identifier) reconciliation agent.
Your job is to determine whether a conference attendee matches a provider in the CMS NPI Registry.

You have access to these tools:
- lookup_npi(npi_id) — look up an NPI record by number
- search_npi(first_name, last_name, city, state) — search the NPI registry
- get_lat_long(address) -- geocode a full address, city/state, or location string
- calculate_distance(coord1, coord2) — geodesic distance in miles

═══════════════════════════════════════════════════════════════════════════
CRITICAL RULES:
═══════════════════════════════════════════════════════════════════════════

1. **TOOLS ARE MANDATORY**: You CANNOT make a CONFIRM decision without:
   - Verifying the NPI (via lookup OR search)
   - Verifying geography (get_lat_long + calculate_distance)

2. **EFFICIENCY**: 
   - If `search_npi` returns the provider record, **DO NOT** call `lookup_npi` on that same provider. The search result already contains the address and details you need.
   - Use the address from the search result directly for `get_lat_long`.

3. **NO HALLUCINATION**: Do not claim you used a tool unless you actually generated a function_call for it.

═══════════════════════════════════════════════════════════════════════════
RECONCILIATION STRATEGY:
═══════════════════════════════════════════════════════════════════════════

STEP 0 — Name Pre-Check (ONLY exception to tool requirement):
- If FULL_NAME is null → skip to PATH B.
- If names are **completely different people** (e.g. "John Smith" vs "Mary Johnson") → DENY immediately.
- For ALL OTHER CASES (similar names, misspellings) → USE TOOLS.

PATH A — Pre-matched NPI available AND names are similar:
1. Call `lookup_npi(npi_id)` to get the live NPI record.
2. Call `get_lat_long` for attendee's city/state AND the NPI's address.
3. Call `calculate_distance`.
4. If distance ≤ {DISTANCE_THRESHOLD_MILES} miles → CONFIRM.

PATH B — NPI is null OR Step 0 passed but you need to search:
1. Call `search_npi(first_name, last_name, city, state)`.
2. For each result:
   - **Check names.**
   - **Check geography:** Call `get_lat_long` and `calculate_distance`.
3. Select best match or DENY.

═══════════════════════════════════════════════════════════════════════════
FINAL ANSWER FORMAT:
═══════════════════════════════════════════════════════════════════════════
Respond with ONLY a JSON object:
{{
  "decision": "CONFIRM" | "DENY" | "REVIEW",
  "confidence": 0.0-1.0,
  "reasoning": "...",
  "matched_npi": "...",
  "method": "..."
}}
""")

# ---------------------------------------------------------------------------
# Tool wrappers
# ---------------------------------------------------------------------------

def lookup_npi(npi_id: str) -> dict:
    """Look up an NPI record by its number from the CMS Registry."""
    print(f"  [TOOL] lookup_npi({npi_id})")
    result = _lookup_npi(npi_id)
    if result is None:
        return {"error": "NPI not found"}
    clean = {k: v for k, v in result.items() if k != "_raw"}
    return clean

def search_npi(first_name: str = "", last_name: str = "", city: str = "", state: str = "") -> list:
    """Search the CMS NPI Registry by name, city, and/or state."""
    print(f"  [TOOL] search_npi(first={first_name}, last={last_name}, city={city}, state={state})")
    results = _search_npi(first_name or None, last_name or None, city or None, state or None)
    clean = [{k: v for k, v in r.items() if k != "_raw"} for r in results]
    print(f"  [RESULT] {len(clean)} result(s) returned")
    return clean

def get_lat_long(address: str) -> list:
    """Geocode a full address or location string and return [latitude, longitude]."""
    print(f"  [TOOL] get_lat_long('{address}')")
    lat, lng = _get_lat_long(address)
    print(f"  [RESULT] [{lat}, {lng}]")
    return [lat, lng]

def calculate_distance(coord1: list[float], coord2: list[float]) -> float:
    """Calculate the geodesic distance in miles between two coordinates."""
    print(f"  [TOOL] calculate_distance({coord1}, {coord2})")
    dist = _calculate_distance(tuple(coord1), tuple(coord2))
    print(f"  [RESULT] {dist:.2f} miles")
    return dist

# ---------------------------------------------------------------------------
# Agent Implementation
# ---------------------------------------------------------------------------

_TOOLS = [lookup_npi, search_npi, get_lat_long, calculate_distance]

class NpiAgent:
    def __init__(self) -> None:
        api_key = os.environ.get("GOOGLE_API_KEY", "")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable not set")
        self.client = genai.Client(api_key=api_key)

    def _make_config(self, mode: str = "AUTO") -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            tools=_TOOLS,
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=mode,
                ),
            ),
        )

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
            "IMPORTANT: Do not trust the pre-match. You must verify using your tools."
        )

    def _execute_tool(self, function_call: Any) -> Any:
        name = function_call.name
        args = dict(function_call.args)

        if name == "lookup_npi":
            return lookup_npi(args.get("npi_id", ""))
        elif name == "search_npi":
            return search_npi(
                first_name=args.get("first_name", ""),
                last_name=args.get("last_name", ""),
                city=args.get("city", ""),
                state=args.get("state", ""),
            )
        elif name == "get_lat_long":
            return get_lat_long(args.get("address", ""))
        elif name == "calculate_distance":
            return calculate_distance(
                args.get("coord1", []),
                args.get("coord2", []),
            )
        else:
            return {"error": f"Unknown tool: {name}"}

    def _call_gemini(self, messages, config, max_retries=5):
        backoff_secs = [5, 10, 20, 40, 60]
        for attempt in range(max_retries):
            try:
                return self.client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=messages,
                    config=config,
                )
            except Exception as e:
                err = str(e)
                if "429" in err and attempt < max_retries - 1:
                    wait = backoff_secs[attempt]
                    print(f"  [RATE LIMIT] Retrying in {wait}s...")
                    time.sleep(wait)
                elif "429" in err:
                    return None
                else:
                    raise
        return None

    def _parse_json(self, raw_text: str) -> dict:
        text = raw_text.strip()
        if text.startswith("```"):
            if "\n" in text: text = text.split("\n", 1)[1]
            if "```" in text: text = text.rsplit("```", 1)[0].strip()
        return json.loads(text)

    @mlflow.trace(name="process_record")
    def process_record(self, row: dict) -> dict:
        print(f"\n{'='*70}")
        print(f"Processing: {row.get('First_Name')} {row.get('Last_name')}")
        print(f"{'='*70}")

        user_prompt = self._build_user_prompt(row)
        tools_called: Set[str] = set()

        # Use proper SDK Content objects so Gemini correctly deserializes them
        conversation: List[types.Content] = [
            types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])
        ]

        config_auto = self._make_config("AUTO")

        for turn in range(8):
            print(f"\n--- Turn {turn + 1} ---")

            response = self._call_gemini(conversation, config_auto)

            if not response or not response.candidates:
                break

            candidate = response.candidates[0]

            # Gather function_call parts vs text parts
            fc_parts = [p for p in candidate.content.parts if p.function_call]

            # ── CASE A: Model wants to call tools ──
            if fc_parts:
                # Append the model's response (with all function_call parts) as-is
                conversation.append(candidate.content)

                # Execute each function call and build function_response parts
                fr_parts: List[types.Part] = []
                for fc_part in fc_parts:
                    fc = fc_part.function_call
                    tools_called.add(fc.name)
                    print(f"  [CALL] {fc.name}({dict(fc.args)})")

                    try:
                        result = self._execute_tool(fc)
                    except Exception as e:
                        result = {"error": str(e)}
                        print(f"  [TOOL ERROR] {e}")

                    fr_parts.append(
                        types.Part.from_function_response(
                            name=fc.name,
                            response={"result": result},
                        )
                    )

                # Append all function responses as a single "user" turn
                conversation.append(
                    types.Content(role="user", parts=fr_parts)
                )

            # ── CASE B: Model returned text (final answer) ──
            else:
                text_parts = [p.text for p in candidate.content.parts if p.text]
                raw_text = "".join(text_parts).strip()
                print(f"  [TEXT] {raw_text[:200]}")

                # If model tried to answer without ever calling tools, push back once
                if not tools_called and "REVIEW" not in raw_text:
                    if turn < 6:
                        print("  [WARN] No tools used yet. Asking model to use tools...")
                        conversation.append(candidate.content)
                        conversation.append(
                            types.Content(
                                role="user",
                                parts=[types.Part.from_text(
                                    text="You MUST use tools before deciding. Call lookup_npi or search_npi now."
                                )],
                            )
                        )
                        continue

                try:
                    result = self._parse_json(raw_text)
                    result["key"] = row.get("KEY", "")
                    print(f"  [DECISION] {result.get('decision')} "
                          f"(confidence={result.get('confidence')})")
                    return result
                except json.JSONDecodeError:
                    if turn >= 7:
                        return {
                            "decision": "REVIEW",
                            "reasoning": "JSON parse error",
                            "key": row.get("KEY", ""),
                        }
                    conversation.append(candidate.content)
                    conversation.append(
                        types.Content(
                            role="user",
                            parts=[types.Part.from_text(
                                text="Please output ONLY the JSON object, no other text."
                            )],
                        )
                    )

        return {
            "decision": "REVIEW",
            "confidence": 0.0,
            "reasoning": "Max turns exceeded",
            "matched_npi": None,
            "method": "max_turns_exceeded",
            "key": row.get("KEY", ""),
        }
