"""Generate an entirely offline engineering demonstration report."""
import argparse
import json
from pathlib import Path
from .prompt_lab import run
from .grounded_qa import evaluate, ragas_records
from .crew import run_crew, single_pass, summarize

def report() -> dict:
    metrics, rows = evaluate()
    return {
        "scope": "Original synthetic finance examples; deterministic offline execution, no model API",
        "prompt_lab": run(),
        "grounded_qa": {"metrics": metrics, "questions": rows},
        "agent_workflow": {
            "simple_crew": summarize(run_crew(["nav", "fees"])),
            "single_pass": summarize(single_pass(["nav", "fees"])),
            "injected_omission": summarize(run_crew(["nav", "fees"], simulate_omission=True)),
            "unsatisfiable_guard": summarize(run_crew(["nav", "unknown_topic"])),
        },
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Write report JSON (default: stdout)")
    parser.add_argument("--ragas-export", type=Path, help="Write reference/context rows; no RAGAS scoring")
    options = parser.parse_args()
    data = report()
    if options.report:
        options.report.parent.mkdir(parents=True, exist_ok=True)
        options.report.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {options.report}")
    else:
        print(json.dumps(data, indent=2))
    if options.ragas_export:
        options.ragas_export.parent.mkdir(parents=True, exist_ok=True)
        entries = ragas_records(data["grounded_qa"]["questions"])
        options.ragas_export.write_text("".join(json.dumps(r) + "\n" for r in entries), encoding="utf-8")
        print(f"Wrote {options.ragas_export}")

if __name__ == "__main__":
    main()
