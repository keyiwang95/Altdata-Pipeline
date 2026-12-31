from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from altdata.config import Universe
from altdata.graph.build import article_mapping, build_graph, peers, to_cypher
from altdata.llm.evaluate import evaluate_backend, load_cases
from altdata.llm.extract import (
    KPI,
    AnthropicBackend,
    RuleBasedBackend,
    extract_kpis,
    is_grounded,
    numbers_in,
    validate,
)
from altdata.quality import checks


# ---- config / graph ------------------------------------------------------
def test_universe_file_is_valid(universe: Universe):
    assert len(universe.companies) == 15
    assert universe.get("NFLX").cik10 == "0001065280"


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda c: c[1].update(ticker=c[0]["ticker"]), "duplicate tickers"),
        (lambda c: c[1].update(articles=c[0]["articles"]), "more than one company"),
        (lambda c: c[0].update(competitors=["NOPE"]), "not in universe"),
    ],
)
def test_universe_rejects_inconsistent_mappings(universe: Universe, mutate, message):
    companies = universe.model_dump()["companies"][:2]
    mutate(companies)
    with pytest.raises(ValueError, match=message):
        Universe.model_validate({"companies": companies})


def test_graph_mapping_and_peers(universe: Universe):
    g = build_graph(universe)
    mapping = article_mapping(g)
    assert len(mapping) == sum(len(c.articles) for c in universe.companies)
    assert set(mapping[mapping.ticker == "TSLA"].article) >= {"Tesla,_Inc.", "Tesla_Model_Y"}
    assert peers(g, "UBER") == ["DASH"]
    assert peers(g, "COIN") == ["HOOD"]  # declared from either side, and same sector
    assert peers(g, "NFLX") == []
    with pytest.raises(KeyError):
        peers(g, "NOPE")


def test_cypher_export_is_idempotent_and_escaped():
    u = Universe.model_validate(
        {
            "companies": [
                {
                    "ticker": "X",
                    "name": "O'Brien & Co",
                    "cik": 1,
                    "sector": "S",
                    "articles": [{"title": "X"}],
                }
            ]
        }
    )
    text = to_cypher(build_graph(u))
    assert "CREATE (" not in text and text.count("MERGE") == 5  # 3 nodes + 2 edges
    assert "name: 'O\\'Brien & Co'" in text
    assert "MERGE (a)-[:TRACKS]->(b);" in text and "MERGE (a)-[:IN_SECTOR]->(b);" in text


# ---- quality -------------------------------------------------------------
def test_quality_checks_catch_each_problem(universe: Universe):
    silver = pd.DataFrame(
        {
            "article": ["Netflix"] * 4,
            "date": [date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 2), date(2026, 1, 9)],
            "views": [10, 20, 20, -1],
        }
    )
    assert not checks.check_unique(silver, ["article", "date"], "u").passed
    assert not checks.check_non_negative(silver, "views", "n").passed
    assert "Roblox" in checks.check_articles_present(silver, universe).detail
    assert not checks.check_freshness(silver, date(2026, 1, 20)).passed
    assert checks.check_freshness(silver, date(2026, 1, 10)).passed
    assert not checks.check_completeness(silver).passed  # 3 distinct days out of 9

    revenue = pd.DataFrame(
        {"ticker": "NFLX", "period_end": [date(2025, 3, 31), date(2025, 6, 30), date(2025, 12, 31)]}
    )
    gap = checks.check_revenue_contiguous(revenue)
    assert not gap.passed and "NFLX" in gap.detail
    assert not checks.check_revenue_coverage(revenue, universe).passed


def test_only_error_severity_blocks_the_pipeline():
    warn = checks.CheckResult("w", False, "warn", "")
    err = checks.CheckResult("e", False, "error", "")
    assert not checks.has_errors([warn]) and checks.has_errors([warn, err])


# ---- LLM extraction ------------------------------------------------------
SOURCE = "Total revenue was $2.4 billion. The company has 61.5 million paid subscribers."


def test_numbers_are_scaled():
    assert numbers_in("$2.4 billion and 61.5 million, up 18% to 1,250") == [
        2.4e9,
        61.5e6,
        18.0,
        1250.0,
    ]


def test_grounding_requires_quote_and_number():
    good = KPI(name="revenue", value=2.4e9, unit="USD", evidence="revenue was $2.4   billion")
    wrong_number = good.model_copy(update={"value": 2.5e9})
    invented_quote = good.model_copy(update={"evidence": "revenue reached $2.4 billion"})
    assert is_grounded(good, SOURCE)  # whitespace and case differences are tolerated
    assert not is_grounded(wrong_number, SOURCE)
    assert not is_grounded(invented_quote, SOURCE)


def test_validate_reports_why_items_were_dropped():
    raw = [
        {
            "name": "revenue",
            "value": 2.4e9,
            "unit": "USD",
            "evidence": "Total revenue was $2.4 billion",
        },
        {
            "name": "revenue",
            "value": 2.4e9,
            "unit": "USD",
            "evidence": "Total revenue was $2.4 billion",
        },
        {"name": "ebitda", "value": 1, "unit": "USD", "evidence": "not a known KPI"},
        {
            "name": "net_income",
            "value": 9e8,
            "unit": "USD",
            "evidence": "net income was $900 million",
        },
    ]
    kpis, rejected = validate(raw, SOURCE)
    assert [k.name for k in kpis] == ["revenue"]
    assert [r.split(":")[0] for r in rejected] == ["duplicate", "schema", "ungrounded"]


def test_rule_backend_on_standard_phrasing():
    kpis, rejected = extract_kpis(SOURCE, RuleBasedBackend())
    assert {k.name: k.value for k in kpis} == {"revenue": 2.4e9, "paid_subscribers": 61.5e6}
    assert not rejected


def test_rule_baseline_is_precise_but_incomplete():
    res = evaluate_backend(RuleBasedBackend())
    assert len(load_cases()) == 5
    # The baseline is fooled by a guidance sentence and by a prior-period
    # comparative, and misses non-standard phrasing: the gap an LLM should close.
    assert res.false_positives == 2 and res.recall < 0.8
    assert res.true_positives + res.false_negatives == 14


class FakeClient:
    """Stands in for anthropic.Anthropic: returns one tool_use block."""

    def __init__(self, kpis: object) -> None:
        self.kpis, self.calls = kpis, []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="..."),
                SimpleNamespace(type="tool_use", input={"kpis": self.kpis}),
            ]
        )


def test_anthropic_backend_forces_the_tool_and_output_is_still_validated():
    client = FakeClient(
        [
            {
                "name": "revenue",
                "value": 2.4e9,
                "unit": "USD",
                "evidence": "Total revenue was $2.4 billion",
            },
            {
                "name": "net_income",
                "value": 5e8,
                "unit": "USD",
                "evidence": "Net income was $500 million",
            },
        ]
    )
    kpis, rejected = extract_kpis(SOURCE, AnthropicBackend(client=client, model="test-model"))
    call = client.calls[0]
    assert call["model"] == "test-model" and call["tool_choice"]["name"] == "record_kpis"
    assert [k.name for k in kpis] == ["revenue"]  # the hallucinated KPI is rejected
    assert rejected == ["ungrounded: net_income=500000000.0"]


def test_anthropic_backend_tolerates_malformed_tool_input():
    assert AnthropicBackend(client=FakeClient("oops"), model="m").extract("text") == []
