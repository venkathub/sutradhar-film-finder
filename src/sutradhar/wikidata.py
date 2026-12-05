"""Small Wikidata SPARQL client with retries and an on-disk raw cache.

Every query result is saved untouched under ``data/raw/wikidata/<run>/`` so a
run can be resumed without re-querying, and so later steps can be re-run
against exactly the same raw data.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import requests

from sutradhar.config import USER_AGENT, WIKIDATA_SPARQL_URL

log = logging.getLogger(__name__)

ENTITY_PREFIX = "http://www.wikidata.org/entity/"
REQUEST_TIMEOUT_SECONDS = 120
MAX_ATTEMPTS = 5
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
POLITE_PAUSE_SECONDS = 1.0


class SparqlError(RuntimeError):
    """Raised when a query still fails after all retries."""


def _retry_delay(response: requests.Response | None, attempt: int) -> float:
    """Honour the server's Retry-After header, else back off exponentially."""
    if response is not None:
        retry_after = response.headers.get("Retry-After", "")
        if retry_after.isdigit():
            return float(retry_after)
    return float(min(2**attempt * 5, 120))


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
        payload = _fetch(name, query)
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = cache_file.with_suffix(".json.tmp")
        tmp_file.write_text(json.dumps(payload), encoding="utf-8")
        tmp_file.replace(cache_file)  # atomic: no half-written cache files
        time.sleep(POLITE_PAUSE_SECONDS)
    return [_flatten(binding) for binding in payload["results"]["bindings"]]


def _fetch(name: str, query: str) -> dict:
    last_problem = "no attempt made"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = None
        try:
            response = requests.post(
                WIKIDATA_SPARQL_URL,
                data={"query": query},
                headers={
                    "Accept": "application/sparql-results+json",
                    "User-Agent": USER_AGENT,
                },
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            last_problem = f"network error: {exc}"
        else:
            if response.status_code == 200:
                try:
                    return response.json()
                except ValueError:
                    # The endpoint can cut a response short when it times out.
                    last_problem = "truncated or invalid JSON response"
            elif response.status_code in RETRYABLE_STATUS:
                last_problem = f"HTTP {response.status_code}"
            else:
                raise SparqlError(
                    f"query '{name}' rejected with HTTP {response.status_code}: "
                    f"{response.text[:500]}"
                )
        if attempt < MAX_ATTEMPTS:
            delay = _retry_delay(response, attempt)
            log.warning("query '%s' attempt %d failed (%s); retrying in %.0fs",
                        name, attempt, last_problem, delay)
            time.sleep(delay)
    raise SparqlError(f"query '{name}' failed after {MAX_ATTEMPTS} attempts: {last_problem}")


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
