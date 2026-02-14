"""
agent.py — NPI Reconciliation Agent.

LLM-first agentic pipeline: Gemini is the orchestrator that decides which
tools to call (lookup_npi, search_npi, get_lat_long, calculate_distance)
and reasons over the results to produce a CONFIRM / DENY / REVIEW decision.

Every step is traced via MLflow for full auditability.
"""

import json
import os
import textwrap
import time

from google import genai
from google.genai import types
import mlflow

from src.tools import calculate_distance, get_lat_long, lookup_npi, search_npi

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
# System prompt — tells the agent HOW to reconcile
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = textwrap.dedent(f"""\
    You are an expert NPI (National Provider Identifier) reconciliation agent.
    Your job is to determine whether a conference attendee matches a provider
    in the CMS NPI Registry.

    You have access to these tools:
      • lookup_npi(npi_id)           — look up an NPI record by number
      • search_npi(first_name, last_name, city, state) — search the NPI registry
      • get_lat_long(city_state)     — geocode a "city, state" or address string
      • calculate_distance(coord1, coord2) — geodesic distance in miles

    MANDATORY RULES:
    - You must NEVER say REVIEW without first attempting search_npi.
    - If PRESCRIBER_NPI is null, you MUST call search_npi to find candidates.
    - You MUST call get_lat_long BEFORE calculate_distance. You cannot
      calculate distance without coordinates. Never skip geocoding.
    - Do NOT claim you used a tool unless you actually called it.
      Only report tools you ACTUALLY invoked in the "method" field.

    RECONCILIATION STRATEGY:

    STEP 0 — Name pre-check (do this FIRST, before any tool calls):
    Compare the attendee's raw name (First_Name + Last_Name) against the
    pre-matched FULL_NAME from the database. Use case-insensitive comparison.
    - If FULL_NAME is null → skip to PATH B (search).
    - If the names are clearly DIFFERENT (e.g. "Vi Tang" vs "OLIVIA TANGNEY",
      or "Vi Tang" vs "TRAVIS TANGUAY") → immediately DENY. No tool calls
      needed. The pre-match was wrong.
    - If the names are the SAME or very similar (minor spelling, spacing,
      or suffix differences are OK, e.g. "amit pande" ≈ "Amit Pande") →
      proceed to PATH A to verify with tools.

    PATH A — NPI is available AND name pre-check passed:
    1. Call lookup_npi(npi_id) to get the live NPI record.
    2. Verify the name from the NPI record also matches.
    3. Call get_lat_long for both the attendee's city/state and the NPI's
       city/state, then call calculate_distance.
    4. If distance ≤ {DISTANCE_THRESHOLD_MILES} miles → strong match signal → CONFIRM.
    5. If distance > threshold, try geocoding the Hospital_Affiliation + State
       (e.g. "Carilion Medical Center, VA") and re-check distance to the NPI
       address. Providers often have a practice address different from mailing.
    6. If distance is STILL out of range, call search_npi with just
       first_name + last_name + state (NO city). If the search returns
       exactly ONE unique result, include that NPI as matched_npi but
       mark as REVIEW (not CONFIRM). If multiple results, also REVIEW
       with matched_npi = null.
    7. Decide CONFIRM or DENY based on the combined evidence.

    PATH B — NPI is null or FULL_NAME is null:
    1. You MUST call search_npi(first_name, last_name, city, state).
    2. If search returns results, evaluate EACH candidate:
       - Compare names for a match.
       - Call get_lat_long + calculate_distance for geographic proximity.
       - Consider Hospital_Affiliation as additional evidence.
    3. If you find a strong candidate → CONFIRM with matched_npi.
    4. If search returns no results, try broadening:
       - search_npi with just first_name + last_name (omit city/state).
       - search_npi with just last_name + state.
    5. Only after exhausting search attempts may you say REVIEW.

    FINAL ANSWER — respond with ONLY a JSON object:
    {{
      "decision": "CONFIRM" | "DENY" | "REVIEW",
      "confidence": <float 0-1>,
      "reasoning": "<short explanation of what tools you called and findings>",
      "matched_npi": "<NPI number or null>",
      "method": "<tools used, e.g. lookup_npi + calculate_distance>"
    }}
""")


# ---------------------------------------------------------------------------
# Tool wrapper functions with proper type hints and docstrings
# for Gemini automatic function calling
# ---------------------------------------------------------------------------
def tool_lookup_npi(npi_id: str) -> dict:
    """Look up an NPI record by its number from the CMS Registry.

    Args:
        npi_id: The NPI number to look up.

    Returns:
        Provider details including name, address, taxonomy.
        Returns empty dict if not found.
    """
    print(f"    🔍 lookup_npi({npi_id})")
    result = lookup_npi(npi_id)
    if result is None:
        print("       ❌ Not found")
        return {"error": "NPI not found"}
    clean = {k: v for k, v in result.items() if k != "_raw"}
    print(f"       ✅ Found: {clean.get('first_name')} {clean.get('last_name')} — {clean.get('city')}, {clean.get('state')}")
    return clean


def tool_search_npi(
    first_name: str = "",
    last_name: str = "",
    city: str = "",
    state: str = "",
) -> list:
    """Search the CMS NPI Registry by name, city, and/or state.

    Args:
        first_name: Provider first name.
        last_name: Provider last name.
        city: City to filter by.
        state: Two-letter state code.

    Returns:
        A list of matching provider records.
    """
    print(f"    🔎 search_npi(first_name={first_name!r}, last_name={last_name!r}, city={city!r}, state={state!r})")
    results = search_npi(
        first_name=first_name or None,
        last_name=last_name or None,
        city=city or None,
        state=state or None,
    )
    clean = [{k: v for k, v in r.items() if k != "_raw"} for r in results]
    print(f"       Found {len(clean)} result(s)")
    for r in clean[:3]:  # show first 3
        print(f"       • {r.get('first_name')} {r.get('last_name')} — NPI {r.get('npi_number')} — {r.get('city')}, {r.get('state')}")
    return clean


def tool_get_lat_long(city_state: str) -> list:
    """Geocode a location string and return latitude and longitude.

    Args:
        city_state: Location string to geocode, e.g. "Seattle, WA"
            or "Carilion Medical Center, VA".

    Returns:
        A list of [latitude, longitude].
    """
    lat, lng = get_lat_long(city_state)
    print(f"    📍 get_lat_long({city_state!r}) → [{lat}, {lng}]")
    return [lat, lng]


def tool_calculate_distance(coord1: list[float], coord2: list[float]) -> float:
    """Calculate the geodesic distance in miles between two coordinates.

    Args:
        coord1: First coordinate as [latitude, longitude].
        coord2: Second coordinate as [latitude, longitude].

    Returns:
        Distance in miles.
    """
    dist = calculate_distance(tuple(coord1), tuple(coord2))
    print(f"    📏 calculate_distance({coord1}, {coord2}) → {dist:.2f} miles")
    return dist


class NpiAgent:
    """LLM-first agent that reconciles attendee records against NPI data."""

    def __init__(self) -> None:
        self.client = genai.Client(
            api_key=os.environ.get("GOOGLE_API_KEY", ""),
        )
        self.config = types.GenerateContentConfig(
            tools=[
                tool_lookup_npi,
                tool_search_npi,
                tool_get_lat_long,
                tool_calculate_distance,
            ],
            system_instruction=SYSTEM_PROMPT,
        )

    # ------------------------------------------------------------------
    # Build the user prompt from a CSV row
    # ------------------------------------------------------------------
    @staticmethod
    def _build_user_prompt(row: dict) -> str:
        """Format the CSV row data into a prompt for the agent."""
        return textwrap.dedent(f"""\
            Reconcile this conference attendee against the NPI Registry.

            RAW CONFERENCE DATA:
              First Name:           {row.get("First_Name")}
              Last Name:            {row.get("Last_name")}
              Hospital Affiliation: {row.get("Hospital_Affiliation")}
              Address:              {row.get("Address")}
              City:                 {row.get("City")}
              State:                {row.get("State")}
              Zip Code:             {row.get("Zip_Code")}

            PRE-MATCHED DATABASE DATA (fuzzy match — may be wrong):
              Prescriber NPI:       {row.get("PRESCRIBER_NPI")}
              Full Name:            {row.get("FULL_NAME")}
              Primary Address:      {row.get("PRIMARY_ADDRESS_LINE_1")}
              Primary City:         {row.get("PRIMARY_CITY")}
              Primary State:        {row.get("PRIMARY_STATE")}
              Primary Zip:          {row.get("Primary_Zip")}

            Use your tools to verify and reconcile. Produce a final JSON decision.
        """)

    # ------------------------------------------------------------------
    # Main processing — Gemini handles the agentic loop automatically
    # ------------------------------------------------------------------
    @mlflow.trace(name="process_record")
    def process_record(self, row: dict) -> dict:
        """Reconcile a single CSV row using the LLM-driven agentic loop.

        The google.genai SDK automatically handles the function calling
        loop: it detects tool calls, executes the Python functions, sends
        results back, and repeats until the model returns a text response.
        """
        user_prompt = self._build_user_prompt(row)

        # Retry with backoff on rate-limit (429) errors
        max_retries = 5
        backoff_secs = [10, 30, 60, 90, 120]
        response = None
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=user_prompt,
                    config=self.config,
                )
                break
            except Exception as e:
                if "429" in str(e) and attempt < max_retries - 1:
                    wait = backoff_secs[attempt]
                    print(f"    ⏳ Rate limited, retrying in {wait}s (attempt {attempt + 1}/{max_retries})...")
                    time.sleep(wait)
                elif "429" in str(e):
                    # All retries exhausted — return graceful fallback
                    print(f"    ❌ Rate limit exhausted after {max_retries} retries, skipping row.")
                    return {
                        "decision": "REVIEW",
                        "confidence": 0.0,
                        "reasoning": "Skipped due to API rate limiting.",
                        "matched_npi": None,
                        "method": "rate_limited",
                        "key": row.get("KEY", ""),
                    }
                else:
                    raise

        # Parse the final text response
        raw_text = response.text.strip()

        # Strip markdown code fences if present
        if raw_text.startswith("```"):
            raw_text = raw_text.split("\n", 1)[1]
            raw_text = raw_text.rsplit("```", 1)[0].strip()

        try:
            result = json.loads(raw_text)
        except (json.JSONDecodeError, Exception):
            result = {
                "decision": "REVIEW",
                "confidence": 0.0,
                "reasoning": f"Could not parse LLM response: {raw_text[:200]}",
                "matched_npi": None,
                "method": "parse_error",
            }

        # Attach the original row key for traceability
        result["key"] = row.get("KEY", "")
        return result
