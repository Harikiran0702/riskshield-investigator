"""Deterministic check that the numbers in each claim appear in the cited tool's result.

It catches invented numbers (a mean that is not in the data, a wrong count). It cannot catch
a real number used in the wrong scope, such as "no fraud in 57 transactions" when outcomes
are known for only 5: that is what the LLM judge is for.
"""

import json
import re
from typing import Any

# IDs such as TXN-0029993, DEV-354-0 and MER-050 are not quantities.
ID_PATTERN = re.compile(r"\b[A-Z]{2,}-[\w-]+")
TIME_PATTERN = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b|\b\d{4}-\d{2}-\d{2}\b")
NUMBER_PATTERN = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(%?)")
# A number followed by a duration unit is the model's own arithmetic ("within 3 minutes").
DURATION_AFTER = re.compile(r"^\s*(?:\w+\s)?(seconds?|secs?|minutes?|mins?|hours?|hrs?|days?)\b")


def _numbers(value: Any, out: list[float]) -> None:
    if isinstance(value, bool):
        out.append(float(value))
    elif isinstance(value, int | float):
        out.append(float(value))
    elif isinstance(value, dict):
        out.append(float(len(value)))
        for v in value.values():
            _numbers(v, out)
    elif isinstance(value, list):
        out.append(float(len(value)))
        for v in value:
            _numbers(v, out)
    elif isinstance(value, str):
        cleaned = ID_PATTERN.sub(" ", value)
        cleaned = TIME_PATTERN.sub(" ", cleaned)
        for match in NUMBER_PATTERN.finditer(cleaned):
            out.append(float(match.group(0).rstrip("%").replace(",", "")))


def _matches(number: float, known: list[float]) -> bool:
    for k in known:
        for candidate in (k, k * 100):  # 0.0298 may be written as 2.98%
            if abs(number - candidate) <= max(0.006, 0.006 * abs(candidate)):
                return True
            if round(candidate, 1) == number or round(candidate) == number:
                return True
    return False


def claim_numbers(claim: str) -> list[float]:
    text = ID_PATTERN.sub(" ", claim)
    text = TIME_PATTERN.sub(" ", text)
    numbers = []
    for match in NUMBER_PATTERN.finditer(text):
        if DURATION_AFTER.match(text[match.end() :]):
            continue
        numbers.append(float(match.group(0).rstrip("%").replace(",", "")))
    return numbers


def check_claim(claim: str, tool_result: dict[str, Any] | None) -> list[str]:
    """Numbers and times in `claim` that do not appear in `tool_result`. Empty = grounded."""
    numbers = claim_numbers(claim)
    times = TIME_PATTERN.findall(ID_PATTERN.sub(" ", claim))
    if tool_result is None:
        return [f"{n:g}" for n in numbers] + times or ["(cited tool returned no data)"]
    known: list[float] = []
    _numbers(tool_result, known)
    text = json.dumps(tool_result)
    missing = [f"{n:g}" for n in numbers if not _matches(n, known)]
    return missing + [t for t in times if t not in text]


def check_case(case_file: dict[str, Any], evidence: dict[str, dict]) -> list[dict[str, Any]]:
    """One row per evidence item: the claim, its source and anything ungrounded."""
    rows = []
    for item in case_file.get("evidence", []):
        missing = check_claim(item["claim"], evidence.get(item["source"]))
        rows.append(
            {
                "claim": item["claim"],
                "source": item["source"],
                "grounded": not missing,
                "ungrounded": missing,
            }
        )
    return rows
