"""Score an extraction backend against a small hand-labelled set.

The labelled set is fictional (invented companies), written to cover the
cases that break naive extraction: prior-period comparatives next to current
figures, guidance, scaled units, and non-standard phrasing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources

from altdata.llm.extract import Backend, _close, extract_kpis


@dataclass(frozen=True)
class EvalResult:
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int
    rejected: int  # backend outputs dropped by schema/grounding checks


def load_cases() -> list[dict]:
    path = resources.files("altdata.llm.eval_data") / "cases.json"
    return list(json.loads(path.read_text()))


def evaluate_backend(backend: Backend, cases: list[dict] | None = None) -> EvalResult:
    tp = fp = fn = rej = 0
    for case in cases or load_cases():
        kpis, rejected = extract_kpis(case["text"], backend)
        rej += len(rejected)
        expected: dict[str, float] = case["expected"]
        got = {k.name: k.value for k in kpis}
        for name, value in got.items():
            if name in expected and _close(value, expected[name]):
                tp += 1
            else:
                fp += 1
        fn += sum(1 for n, v in expected.items() if n not in got or not _close(got[n], v))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return EvalResult(precision, recall, f1, tp, fp, fn, rej)
