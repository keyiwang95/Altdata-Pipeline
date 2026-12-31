"""Command-line interface: ``altdata --help``."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer

from altdata.config import Settings, load_universe

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)


@app.callback()
def _main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.command()
def run(
    source: Annotated[str, typer.Option(help="'live' (APIs) or 'sample' (synthetic)")] = "live",
) -> None:
    """Run the whole pipeline: ingest, transform, quality gate, research."""
    from altdata.flows.pipeline import QualityError, run_pipeline

    if source not in ("live", "sample"):
        raise typer.BadParameter("source must be 'live' or 'sample'")
    try:
        summary = run_pipeline(load_universe(), Settings(), source)  # type: ignore[arg-type]
    except QualityError as exc:
        typer.secho(f"quality gate failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(summary, indent=2, default=str))


@app.command()
def ingest(
    source: Annotated[str, typer.Option(help="'live' or 'sample'")] = "live",
) -> None:
    """Fetch pageviews and company facts into the bronze layer."""
    from altdata.flows.pipeline import step_ingest

    typer.echo(json.dumps(step_ingest(load_universe(), Settings(), source), indent=2))  # type: ignore[arg-type]


@app.command()
def transform() -> None:
    """Run the Spark jobs (bronze -> silver -> gold) and parse revenue."""
    from altdata.flows.pipeline import step_transform

    typer.echo(json.dumps(step_transform(load_universe(), Settings()), indent=2))


@app.command()
def quality() -> None:
    """Run data-quality checks. Exits 1 if an error-severity check fails."""
    from altdata.quality.checks import has_errors, run_checks

    results = run_checks(load_universe(), Settings())
    for r in results:
        mark = "PASS" if r.passed else ("FAIL" if r.severity == "error" else "WARN")
        typer.echo(f"{mark:4}  {r.name:26} {r.detail}")
    if has_errors(results):
        raise typer.Exit(1)


@app.command()
def research() -> None:
    """Adjust the daily series, build the SQL marts and write the research note."""
    from altdata.flows.pipeline import step_research

    settings = Settings()
    typer.echo(json.dumps(step_research(load_universe(), settings), indent=2))
    typer.echo(f"wrote {settings.reports / 'research_note.md'}")


@app.command("validate-universe")
def validate_universe() -> None:
    """Check every Wikipedia title in the universe against the live site."""
    from altdata.http import PoliteSession
    from altdata.ingest.wikimedia import resolve_titles

    universe, settings = load_universe(), Settings()
    titles = [a.title for c in universe.companies for a in c.articles]
    resolved = resolve_titles(PoliteSession(settings.user_agent), titles)
    problems = 0
    for title, canonical in resolved.items():
        if canonical is None:
            typer.echo(f"MISSING   {title}")
            problems += 1
        elif canonical != title:
            typer.echo(f"REDIRECT  {title} -> {canonical}")
            problems += 1
    typer.echo(f"{len(titles) - problems}/{len(titles)} titles are canonical")
    if problems:
        raise typer.Exit(1)


@app.command()
def graph(
    ticker: Annotated[str | None, typer.Option(help="Show peers of this ticker")] = None,
    cypher: Annotated[Path | None, typer.Option(help="Write a Neo4j Cypher export here")] = None,
) -> None:
    """Inspect or export the knowledge graph."""
    from altdata.graph.build import article_mapping, build_graph, peers, to_cypher

    g = build_graph(load_universe())
    if cypher:
        cypher.write_text(to_cypher(g))
        typer.echo(f"wrote {cypher}")
    elif ticker:
        typer.echo(f"peers of {ticker}: {', '.join(peers(g, ticker)) or 'none'}")
    else:
        typer.echo(f"{g.number_of_nodes()} nodes, {g.number_of_edges()} edges")
        typer.echo(article_mapping(g).to_string(index=False))


@app.command()
def extract(
    path: Annotated[Path, typer.Argument(help="Text file with earnings prose")],
    rules: Annotated[bool, typer.Option("--rules", help="Force the regex baseline")] = False,
) -> None:
    """Extract KPIs from a text file (LLM if ANTHROPIC_API_KEY is set)."""
    from altdata.llm.extract import RuleBasedBackend, default_backend, extract_kpis

    backend = RuleBasedBackend() if rules else default_backend()
    kpis, rejected = extract_kpis(path.read_text(), backend)
    typer.echo(
        json.dumps(
            {
                "backend": type(backend).__name__,
                "kpis": [k.model_dump() for k in kpis],
                "rejected": rejected,
            },
            indent=2,
        )
    )


@app.command("eval-extract")
def eval_extract(
    rules: Annotated[bool, typer.Option("--rules", help="Force the regex baseline")] = False,
) -> None:
    """Score the extraction backend on the labelled evaluation set."""
    from altdata.llm.evaluate import evaluate_backend
    from altdata.llm.extract import RuleBasedBackend, default_backend

    backend = RuleBasedBackend() if rules else default_backend()
    result = asdict(evaluate_backend(backend))
    typer.echo(json.dumps({"backend": type(backend).__name__, **result}, indent=2))


if __name__ == "__main__":
    app()
