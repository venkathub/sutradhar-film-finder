"""Small Wikidata SPARQL client with an on-disk raw cache.

Every query result is saved untouched under ``data/raw/wikidata/<run>/`` so a
run can be resumed without re-querying, and so later steps can be re-run
against exactly the same raw data.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from sutradhar.config import WIKIDATA_SPARQL_URL
from sutradhar.http import post_json

log = logging.getLogger(__name__)

ENTITY_PREFIX = "http://www.wikidata.org/entity/"
POLITE_PAUSE_SECONDS = 1.0


def run_query(name: str, query: str, cache_dir: Path) -> list[dict[str, str]]:
    """Run a SPARQL SELECT and return rows as ``{variable: value}`` dicts.

    Entity URIs are shortened to bare QIDs. The raw JSON response is cached as
    ``<cache_dir>/<name>.json`` and reused if it already exists.
    """
    cache_file = cache_dir / f"{name}.json"
    if cache_file.exists():
        log.info("cache hit: %s", name)
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        payload = post_json(WIKIDATA_SPARQL_URL, {"query": query}, name=name,
                            accept="application/sparql-results+json")
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = cache_file.with_suffix(".json.tmp")
        tmp_file.write_text(json.dumps(payload), encoding="utf-8")
        tmp_file.replace(cache_file)  # atomic: no half-written cache files
        log.info("fetched %s: %d rows", name, len(payload["results"]["bindings"]))
        time.sleep(POLITE_PAUSE_SECONDS)
    return [_flatten(binding) for binding in payload["results"]["bindings"]]


def read_cached(cache_file: Path) -> list[dict[str, str]]:
    """Rows of a result already saved by ``run_query``."""
    payload = json.loads(cache_file.read_text(encoding="utf-8"))
    return [_flatten(binding) for binding in payload["results"]["bindings"]]


def _flatten(binding: dict) -> dict[str, str]:
    row = {}
    for variable, cell in binding.items():
        value = cell["value"]
        if cell["type"] == "uri" and value.startswith(ENTITY_PREFIX):
            value = value[len(ENTITY_PREFIX):]
        row[variable] = value
    return row


def values_clause(variable: str, qids: list[str]) -> str:
    """Build ``VALUES ?var { wd:Q1 wd:Q2 }`` after checking every id is a QID."""
    for qid in qids:
        if not (qid.startswith("Q") and qid[1:].isdigit()):
            raise ValueError(f"not a Wikidata QID: {qid!r}")
    return f"VALUES ?{variable} {{ {' '.join('wd:' + q for q in qids)} }}"
