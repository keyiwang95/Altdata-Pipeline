"""A small knowledge graph of the research universe.

Nodes: ``Company``, ``Article`` (a Wikipedia page), ``Sector``.
Edges: ``(Article)-[:TRACKS]->(Company)``, ``(Company)-[:IN_SECTOR]->(Sector)``,
``(Company)-[:COMPETES_WITH]->(Company)``.

The pipeline uses the graph rather than a flat lookup table for the
article-to-company roll-up, so adding an entity (a product, a brand, a
subsidiary) is a data change, not a code change. NetworkX is the in-process
engine; ``to_cypher`` exports the same graph for Neo4j.
"""

from __future__ import annotations

import networkx as nx
import pandas as pd

from altdata.config import Universe


def build_graph(universe: Universe) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for c in universe.companies:
        g.add_node(("Company", c.ticker), label="Company", ticker=c.ticker, name=c.name, cik=c.cik)
        g.add_node(("Sector", c.sector), label="Sector", name=c.sector)
        g.add_edge(("Company", c.ticker), ("Sector", c.sector), key="IN_SECTOR")
        for a in c.articles:
            g.add_node(("Article", a.title), label="Article", title=a.title, kind=a.kind)
            g.add_edge(("Article", a.title), ("Company", c.ticker), key="TRACKS")
    for c in universe.companies:
        for peer in c.competitors:
            g.add_edge(("Company", c.ticker), ("Company", peer), key="COMPETES_WITH")
    return g


def article_mapping(g: nx.MultiDiGraph) -> pd.DataFrame:
    """Every (article, ticker) pair reachable over a TRACKS edge."""
    rows = [
        {"article": src[1], "ticker": dst[1], "kind": g.nodes[src]["kind"]}
        for src, dst, key in g.edges(keys=True)
        if key == "TRACKS"
    ]
    return pd.DataFrame(rows).sort_values(["ticker", "article"]).reset_index(drop=True)


def peers(g: nx.MultiDiGraph, ticker: str) -> list[str]:
    """Direct competitors (either direction) plus companies in the same sector."""
    node = ("Company", ticker)
    if node not in g:
        raise KeyError(ticker)
    found: set[str] = set()
    for src, dst, key in g.edges(keys=True):
        if key == "COMPETES_WITH" and node in (src, dst):
            found.add(dst[1] if src == node else src[1])
    for _, sector, key in g.out_edges(node, keys=True):
        if key == "IN_SECTOR":
            found.update(src[1] for src, _, k in g.in_edges(sector, keys=True) if k == "IN_SECTOR")
    found.discard(ticker)
    return sorted(found)


def _props(attrs: dict) -> str:
    def lit(v: object) -> str:
        if isinstance(v, str):
            return "'" + v.replace("\\", "\\\\").replace("'", "\\'") + "'"
        return str(v)

    return ", ".join(f"{k}: {lit(v)}" for k, v in attrs.items() if k != "label")


_KEY = {"Company": "ticker", "Article": "title", "Sector": "name"}


def to_cypher(g: nx.MultiDiGraph) -> str:
    """Idempotent Cypher (MERGE) statements that recreate the graph in Neo4j."""
    lines = [
        "CREATE CONSTRAINT company_ticker IF NOT EXISTS "
        "FOR (c:Company) REQUIRE c.ticker IS UNIQUE;",
        "CREATE CONSTRAINT article_title IF NOT EXISTS FOR (a:Article) REQUIRE a.title IS UNIQUE;",
    ]
    for (label, key), attrs in sorted(g.nodes(data=True)):
        k = _KEY[label]
        rest = {a: v for a, v in attrs.items() if a != k}
        merge = f"MERGE (n:{label} {{{_props({k: key})}}})"
        lines.append(f"{merge} SET n += {{{_props(rest)}}};" if _props(rest) else f"{merge};")
    for (sl, sk), (dl, dk), rel in sorted(g.edges(keys=True)):
        lines.append(
            f"MATCH (a:{sl} {{{_props({_KEY[sl]: sk})}}}), (b:{dl} {{{_props({_KEY[dl]: dk})}}}) "
            f"MERGE (a)-[:{rel}]->(b);"
        )
    return "\n".join(lines) + "\n"


def load_neo4j(g: nx.MultiDiGraph, uri: str, user: str, password: str) -> int:
    """Run the Cypher export against a Neo4j instance. Returns statements run."""
    from neo4j import GraphDatabase  # optional dependency: pip install .[graphdb]

    statements = [s for s in to_cypher(g).split(";\n") if s.strip()]
    with GraphDatabase.driver(uri, auth=(user, password)) as driver, driver.session() as session:
        for stmt in statements:
            session.run(stmt)
    return len(statements)
