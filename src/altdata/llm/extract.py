"""Structured KPI extraction from earnings text, with grounding checks.

An LLM is useful here because companies describe the same KPI in many ways.
It is also the part of the pipeline most likely to be confidently wrong, so
nothing it returns is trusted until it passes two mechanical checks:

* **Schema**: the response must validate against :class:`KPI`.
* **Grounding**: the evidence quote must appear verbatim in the source, and
  the stated number must appear inside that quote.

A regex baseline implements the same interface. It runs offline, gives the
LLM a bar to beat in the evaluation, and is the fallback when no API key is
configured.
"""

from __future__ import annotations

import os
import re
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, ValidationError

KPIName = Literal[
    "revenue",
    "operating_income",
    "net_income",
    "paid_subscribers",
    "daily_active_users",
    "monthly_active_users",
    "revenue_growth_yoy",
]
Unit = Literal["USD", "count", "percent"]


class KPI(BaseModel):
    name: KPIName
    value: float = Field(description="Absolute value: dollars, a count, or percent points")
    unit: Unit
    evidence: str = Field(description="Verbatim sentence fragment from the source", min_length=5)


class Backend(Protocol):
    def extract(self, text: str) -> list[dict[str, Any]]: ...


# --------------------------------------------------------------------------
# Grounding
# --------------------------------------------------------------------------
_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "k": 1e3, "m": 1e6, "bn": 1e9, "b": 1e9}
_NUMBER = re.compile(
    r"(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<scale>thousand|million|billion|bn|[kmb])?(?![a-z])",
    re.IGNORECASE,
)


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def numbers_in(text: str) -> list[float]:
    """Every number in ``text`` with its scale word applied."""
    out = []
    for m in _NUMBER.finditer(text):
        scale = _SCALE.get((m.group("scale") or "").lower(), 1.0)
        out.append(float(m.group("num").replace(",", "")) * scale)
    return out


def is_grounded(kpi: KPI, source: str) -> bool:
    if _squash(kpi.evidence) not in _squash(source):
        return False
    return any(_close(kpi.value, n) for n in numbers_in(kpi.evidence))


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


def validate(raw: list[dict[str, Any]], source: str) -> tuple[list[KPI], list[str]]:
    """Split backend output into accepted KPIs and rejection reasons."""
    accepted: list[KPI] = []
    rejected: list[str] = []
    seen: set[str] = set()
    for item in raw:
        try:
            kpi = KPI.model_validate(item)
        except ValidationError as exc:
            rejected.append(f"schema: {exc.errors()[0]['msg']}")
            continue
        if not is_grounded(kpi, source):
            rejected.append(f"ungrounded: {kpi.name}={kpi.value}")
        elif kpi.name in seen:
            rejected.append(f"duplicate: {kpi.name}")
        else:
            seen.add(kpi.name)
            accepted.append(kpi)
    return accepted, rejected


def extract_kpis(text: str, backend: Backend) -> tuple[list[KPI], list[str]]:
    return validate(backend.extract(text), text)


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------
_MONEY = r"\$\s*(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<scale>thousand|million|billion)?"
_COUNT = r"(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<scale>thousand|million|billion)?"
_RULES: list[tuple[KPIName, Unit, str]] = [
    ("revenue", "USD", rf"(?:total\s+)?revenues?\s+(?:of|was|were|totaled|reached)\s+{_MONEY}"),
    ("operating_income", "USD", rf"operating income\s+(?:of|was|totaled|reached)\s+{_MONEY}"),
    ("net_income", "USD", rf"net income\s+(?:of|was|totaled|reached)\s+{_MONEY}"),
    ("paid_subscribers", "count", rf"{_COUNT}\s+paid\s+(?:subscribers|memberships|members)"),
    ("daily_active_users", "count", rf"{_COUNT}\s+daily active users"),
    ("monthly_active_users", "count", rf"{_COUNT}\s+monthly active users"),
    (
        "revenue_growth_yoy",
        "percent",
        r"revenues?\s+(?:grew|increased|rose|up)\s+(?:by\s+)?(?P<num>\d+(?:\.\d+)?)\s*%",
    ),
]


class RuleBasedBackend:
    """Regex baseline: precise on standard phrasing, blind to everything else."""

    def extract(self, text: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name, unit, pattern in _RULES:
            m = re.search(pattern, text, re.IGNORECASE)
            if not m:
                continue
            groups = m.groupdict()
            scale = _SCALE.get((groups.get("scale") or "").lower(), 1.0)
            value = float(groups["num"].replace(",", "")) * scale
            out.append({"name": name, "value": value, "unit": unit, "evidence": m.group(0)})
        return out


SYSTEM_PROMPT = (
    "You extract key performance indicators from company earnings text. "
    "Report only figures for the current reporting period, never prior-period "
    "comparatives or guidance. Convert scaled figures to absolute values "
    '("$1.2 billion" -> 1200000000). For each KPI, quote the exact text that '
    "states it, copied character for character. If a KPI is not stated, omit it."
)

TOOL = {
    "name": "record_kpis",
    "description": "Record the KPIs found in the text.",
    "input_schema": {
        "type": "object",
        "properties": {"kpis": {"type": "array", "items": KPI.model_json_schema()}},
        "required": ["kpis"],
    },
}


class AnthropicBackend:
    """Tool-use extraction: the model must answer through a JSON schema."""

    def __init__(self, client: Any | None = None, model: str | None = None) -> None:
        if client is None:
            import anthropic  # optional dependency: pip install .[llm]

            client = anthropic.Anthropic()
        self._client: Any = client
        self._model = model or os.environ.get("ALTDATA_LLM_MODEL", "claude-sonnet-5-6")

    def extract(self, text: str) -> list[dict[str, Any]]:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=2000,
            system=SYSTEM_PROMPT,
            tools=[TOOL],
            tool_choice={"type": "tool", "name": TOOL["name"]},
            messages=[{"role": "user", "content": text}],
        )
        for block in response.content:
            if getattr(block, "type", None) == "tool_use":
                kpis = block.input.get("kpis", [])
                return list(kpis) if isinstance(kpis, list) else []
        return []


def default_backend() -> Backend:
    """The LLM when an API key is configured, otherwise the regex baseline."""
    return AnthropicBackend() if os.environ.get("ANTHROPIC_API_KEY") else RuleBasedBackend()
