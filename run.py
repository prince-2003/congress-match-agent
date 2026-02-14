"""
run.py — NPI Reconciliation runner.

Reads the attendee CSV, runs each row through the NPI Agent, and
streams results to an output CSV row-by-row (crash-safe).
MLflow traces are persisted to ./mlruns.
"""

import csv
import json
import time

import pandas as pd

from src.agent import NpiAgent

# Columns we extract from the agent's JSON response
DECISION_COLS = ["decision", "confidence", "reasoning", "matched_npi", "method"]
OUTPUT_PATH = "data/output_results.csv"


def main() -> None:
    # Load CSV and normalise "null" strings to real None
    df = pd.read_csv("data/input_attendees.csv", skipinitialspace=True)
    df = df.where(df != "null", None)

    agent = NpiAgent()
    all_columns = list(df.columns) + DECISION_COLS

    # Write header + stream each row as it completes
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_columns)
        writer.writeheader()

        results = []
        for idx, row in df.iterrows():
            row_dict = row.to_dict()
            key = row_dict.get("KEY", f"row_{idx}")
            print(f"\n{'='*60}")
            print(f"  Processing ({idx + 1}/{len(df)}): {key}")
            print(f"{'='*60}")

            result = agent.process_record(row_dict)
            print(json.dumps(result, indent=2))

            # Merge original row + decision fields and write immediately
            out_row = {**row_dict, **{col: result.get(col) for col in DECISION_COLS}}
            writer.writerow(out_row)
            f.flush()  # force write to disk

            results.append(out_row)

            # Delay to avoid Gemini free-tier rate limits (~15 RPM)
            time.sleep(15)

    # ---- Summary --------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"  SUMMARY  ({len(results)} records)")
    print(f"{'='*60}")
    for r in results:
        print(f"  {str(r.get('decision', '?')):8s}  "
              f"NPI={str(r.get('matched_npi', '—')):15s}  "
              f"{r.get('KEY', '')}")

    print(f"\n✅  Results written to {OUTPUT_PATH}")
    print("   Check ./mlruns for MLflow trace data.\n")


if __name__ == "__main__":
    main()
