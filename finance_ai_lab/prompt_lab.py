"""Structured extraction with golden references and provider-independent scoring."""
import json
import math
import re
from typing import Callable
from .data import EXTRACTION

STRATEGIES = ("zero_shot", "few_shot", "structured", "checklist")
FIELDS = ("fund", "nav_usdm", "fee_bps")

def make_prompt(text: str, strategy: str) -> str:
    if strategy not in STRATEGIES:
        raise ValueError("Unknown prompting strategy")
    common = "Extract only explicit finance facts. Use null for missing values; never infer. Return JSON with fund, nav_usdm, fee_bps."
    extra = {
        "zero_shot": "",
        "few_shot": ' Example: Fund: Pine. Fee bps: 50. -> {"fund":"Pine","nav_usdm":null,"fee_bps":50}.',
        "structured": " Types: fund string or null; nav_usdm number or null; fee_bps integer or null. No extra keys.",
        "checklist": " Check field names, numeric types, missing values and unit consistency before returning JSON.",
    }
    return f"{common}{extra[strategy]}\nRecord: {text}"

def offline_reply(text: str, strategy: str) -> str:
    """Transparent deterministic test provider; no LLM accuracy claim."""
    make_prompt(text, strategy)
    fund = re.search(r"\bFund:\s*([A-Za-z]+)", text)
    nav = re.search(r"\bNAV USDm:\s*(\d+(?:\.\d+)?)", text)
    fee = re.search(r"\bFee bps:\s*(\d+)", text)
    return json.dumps({
        "fund": fund.group(1) if fund else None,
        "nav_usdm": float(nav.group(1)) if nav else None,
        "fee_bps": int(fee.group(1)) if fee else None,
    })

def parse_reply(raw: str) -> dict:
    obj = json.loads(raw)
    if not isinstance(obj, dict) or set(obj) != set(FIELDS):
        raise ValueError("Expected exactly three schema fields")
    if obj["fund"] is not None and (not isinstance(obj["fund"], str) or not obj["fund"]):
        raise ValueError("fund must be a nonempty string or null")
    nav = obj["nav_usdm"]
    if nav is not None and (type(nav) not in (int, float) or not math.isfinite(nav) or nav < 0):
        raise ValueError("NAV must be a finite nonnegative number or null")
    fee = obj["fee_bps"]
    if fee is not None and (type(fee) is not int or fee < 0):
        raise ValueError("Fee must be a nonnegative integer or null")
    return obj

def evaluate_strategy(strategy: str, provider: Callable[[str, str], str] = offline_reply) -> dict:
    parsed = correct = exact = 0
    for text, expected in EXTRACTION:
        try:
            response = parse_reply(provider(text, strategy))
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        parsed += 1
        matches = sum(response[k] == expected[k] for k in FIELDS)
        correct += matches
        exact += matches == len(FIELDS)
    n = len(EXTRACTION)
    return {"strategy": strategy, "examples": n, "parse_rate": parsed / n,
            "field_accuracy": correct / (n * len(FIELDS)), "exact_record_rate": exact / n}

def run() -> dict:
    return {"provider": "deterministic offline parser; not a model comparison",
            "results": [evaluate_strategy(s) for s in STRATEGIES]}
