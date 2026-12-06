"""Phase 2b: download cast, crew, genre and runtime statements from Wikidata.

Raw results land in the same per-run cache as the seed queries
(``data/raw/wikidata/<run>/credit_*.json``). Nothing is filtered or cleaned
here; Phase 3 keeps only rows that belong to seed films.
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from sutradhar import config, ledger
from sutradhar.seed import indian_scope
from sutradhar.wikidata import run_query, values_clause

log = logging.getLogger(__name__)

# Statements whose value is an entity (a person or a genre).
ENTITY_PROPERTIES = {
    "cast": "P161",
    "director": "P57",
    "producer": "P162",
    "screenwriter": "P58",
    "composer": "P86",
    "cinematographer": "P344",
    "editor": "P1040",
    "genre": "P136",
}
P_DURATION = "P2047"
P_CHARACTER_ROLE = "P453"         # qualifier: the character, as a Wikidata item
P_CHARACTER_NAME = "P4633"        # qualifier: the character's name, as text
ADDED_BATCH_SIZE = 300
LABEL_LANGUAGES = '"en", "mul"'   # many labels exist only under the "mul" default


def entity_query(scope: str, prop: str) -> str:
    """Rows of (film, value, value label, label language, value IMDb id)."""
    return (
        "SELECT DISTINCT ?f ?v ?vLabel (LANG(?vLabel) AS ?vLang) ?vImdb WHERE { "
        f"{scope} ?f wdt:{prop} ?v . "
        f"OPTIONAL {{ ?v rdfs:label ?vLabel . FILTER(LANG(?vLabel) IN ({LABEL_LANGUAGES})) }} "
        f"OPTIONAL {{ ?v wdt:{config.P_IMDB_ID} ?vImdb }} }}"
    )


def cast_role_query(scope: str) -> str:
    """Rows of (film, actor, character item, character label, character name text)."""
    cast = ENTITY_PROPERTIES["cast"]
    return (
        "SELECT DISTINCT ?f ?v ?role ?roleLabel ?roleName WHERE { "
        f"{scope} ?f p:{cast} ?statement . ?statement ps:{cast} ?v . "
        f"{{ ?statement pq:{P_CHARACTER_ROLE} ?role . "
        f"OPTIONAL {{ ?role rdfs:label ?roleLabel . FILTER(LANG(?roleLabel) IN ({LABEL_LANGUAGES})) }} }} "
        f"UNION {{ ?statement pq:{P_CHARACTER_NAME} ?roleName }} }}"
    )


def duration_query(scope: str) -> str:
    return f"SELECT DISTINCT ?f ?v WHERE {{ {scope} ?f wdt:{P_DURATION} ?v . }}"


def build_queries(scope: str, prefix: str) -> dict[str, str]:
    queries = {f"{prefix}_{name}": entity_query(scope, prop) for name, prop in ENTITY_PROPERTIES.items()}
    queries[f"{prefix}_cast_roles"] = cast_role_query(scope)
    queries[f"{prefix}_duration"] = duration_query(scope)
    return queries


def ingest(run_id: str) -> dict:
    """Fetch credits for all Indian-origin items, then for films added from the lists.

    Added films have no Indian country on Wikidata, so the country-based scope
    misses them; they are fetched by explicit id in batches.
    """
    cache_dir = config.RAW_WIKIDATA_DIR / run_id
    queries = build_queries(indian_scope(), "credit")

    added_file = config.SEED_DIR / run_id / "films_added_from_lists.parquet"
    if added_file.exists():
        added_qids = list(pd.read_parquet(added_file)["qid"])
        # The ledger keeps earlier batches fixed when a later run adds more films.
        for group_number, group in enumerate(ledger.groups(cache_dir / "added_credit_ledger.json", added_qids)):
            for number, start in enumerate(range(0, len(group), ADDED_BATCH_SIZE)):
                scope = values_clause("f", group[start:start + ADDED_BATCH_SIZE])
                queries.update(build_queries(scope, f"{ledger.prefix('added', group_number)}{number:03d}_credit"))

    report: dict[str, dict[str, int]] = {}
    films: dict[str, set[str]] = {}
    for name, query in queries.items():
        rows = run_query(name, query, cache_dir)
        kind = name.split("_", 1)[1] if name.startswith("added") else name
        report.setdefault(kind, {"rows": 0})["rows"] += len(rows)
        films.setdefault(kind, set()).update(row["f"] for row in rows)
    for kind in report:
        report[kind]["films"] = len(films[kind])
    (cache_dir / "credits_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
