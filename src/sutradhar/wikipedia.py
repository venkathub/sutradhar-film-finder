"""Phase 2a: download English Wikipedia article wikitext for every seed film.

Articles are requested 50 titles at a time (the API limit) and each batch is
stored untouched as ``data/raw/wikipedia/<run>/batch_NNNNN.json.gz``. A batch
file that already exists is skipped, so an interrupted run resumes.

Each page carries its revision id (for attribution) and its Wikidata QID (so
later steps join on QID, never on title).
"""

from __future__ import annotations

import gzip
import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from sutradhar import config, ledger
from sutradhar.http import FetchError, post_json

log = logging.getLogger(__name__)

TITLES_PER_REQUEST = 50
POLITE_PAUSE_SECONDS = 0.5
MAX_CONTINUATIONS = 60
RETRYABLE_API_ERRORS = {"maxlag", "ratelimited", "readonly"}

BASE_PARAMS = {
    "action": "query",
    "format": "json",
    "formatversion": "2",
    "prop": "revisions|pageprops",
    "rvprop": "ids|timestamp|content",
    "rvslots": "main",
    "ppprop": "wikibase_item",
    "redirects": "1",
    "maxlag": "5",  # ask the servers to refuse us when they are under load
}


def batched(items: list[str], size: int) -> Iterator[list[str]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _is_busy(payload: dict) -> bool:
    return payload.get("error", {}).get("code") in RETRYABLE_API_ERRORS


def fetch_batch(titles: list[str], name: str) -> list[dict]:
    """Fetch one batch, following continuations until every page is complete.

    A single response is size-limited, so the API may return some pages
    without content plus a ``continue`` token; all responses are returned.
    """
    responses = []
    continuation: dict[str, str] = {}
    for _ in range(MAX_CONTINUATIONS):
        params = {**BASE_PARAMS, "titles": "|".join(titles), **continuation}
        payload = post_json(config.WIKIPEDIA_API_URL, params, name=name, should_retry_payload=_is_busy)
        if "error" in payload:
            raise FetchError(f"Wikipedia API error for '{name}': {payload['error']}")
        responses.append(payload)
        if "continue" not in payload:
            return responses
        continuation = {key: str(value) for key, value in payload["continue"].items()}
        time.sleep(POLITE_PAUSE_SECONDS)
    raise FetchError(f"'{name}' did not finish after {MAX_CONTINUATIONS} continuations")


def iter_pages(batch_file: Path) -> Iterator[dict]:
    """Yield each page once per batch file, merged across continuation responses."""
    with gzip.open(batch_file, "rt", encoding="utf-8") as handle:
        batch = json.load(handle)
    yield from merge_pages(batch["responses"])


def merge_pages(responses: list[dict]) -> list[dict]:
    """Combine continuation responses into one record per page."""
    merged: dict[str, dict] = {}
    for response in responses:
        for page in response.get("query", {}).get("pages", []):
            record = merged.setdefault(page["title"], {
                "title": page["title"], "pageid": page.get("pageid"),
                "missing": bool(page.get("missing") or page.get("invalid")),
                "qid": None, "revid": None, "timestamp": None, "wikitext": None,
            })
            record["qid"] = page.get("pageprops", {}).get("wikibase_item") or record["qid"]
            for revision in page.get("revisions", []):
                content = revision.get("slots", {}).get("main", {}).get("content")
                if content is not None:
                    record.update(revid=revision.get("revid"), timestamp=revision.get("timestamp"),
                                  wikitext=content)
    return list(merged.values())


def downloaded_qids(out_dir: Path) -> set[str]:
    """Wikidata ids of the pages whose text is saved under ``out_dir``."""
    return {page["qid"] for batch_file in sorted(out_dir.glob("*batch*_[0-9]*.json.gz"))
            for page in iter_pages(batch_file) if page["wikitext"] is not None and page["qid"]}


def summarise(out_dir: Path, seed_qids: set[str], titles_requested: int) -> dict:
    with_text = missing = no_qid = 0
    returned_qids: set[str] = set()
    for batch_file in sorted(out_dir.glob("*batch*_[0-9]*.json.gz")):
        for page in iter_pages(batch_file):
            if page["missing"]:
                missing += 1
            elif page["wikitext"] is not None:
                with_text += 1
                if page["qid"]:
                    returned_qids.add(page["qid"])
                else:
                    no_qid += 1
    return {
        "titles_requested": titles_requested,
        "pages_with_wikitext": with_text,
        "pages_missing": missing,
        "pages_without_wikidata_id": no_qid,
        "seed_films_matched_by_qid": len(returned_qids & seed_qids),
        "pages_whose_qid_is_not_a_seed_film": len(returned_qids - seed_qids),
    }


def download_articles(titles: list[str], out_dir: Path, prefix: str) -> None:
    """Fetch ``titles`` in batches into ``<prefix>_NNNNN.json.gz``, skipping existing files.

    Batch files are numbered by position, so a given prefix must always be
    called with the same title list; new titles go under a new prefix.
    """
    batches = list(batched(titles, TITLES_PER_REQUEST))
    for number, batch_titles in enumerate(batches):
        batch_file = out_dir / f"{prefix}_{number:05d}.json.gz"
        if batch_file.exists():
            continue
        responses = fetch_batch(batch_titles, name=batch_file.stem)
        tmp_file = batch_file.with_suffix(".tmp")
        with gzip.open(tmp_file, "wt", encoding="utf-8") as handle:
            json.dump({"titles": batch_titles, "responses": responses}, handle)
        tmp_file.replace(batch_file)
        if number % 25 == 0:
            log.info("wikipedia: %s %d of %d", prefix, number + 1, len(batches))
        time.sleep(POLITE_PAUSE_SECONDS)


def ingest(run_id: str) -> dict:
    """Download articles for seed films, then for films added from the lists."""
    seed_dir = config.SEED_DIR / run_id
    out_dir = config.RAW_WIKIPEDIA_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    films = pd.read_parquet(seed_dir / "films_seed.parquet")
    with_article = films[films["enwiki_title"].notna()]
    download_articles(sorted(set(with_article["enwiki_title"])), out_dir, "batch")

    added_file = seed_dir / "films_added_from_lists.parquet"
    if added_file.exists():
        added = pd.read_parquet(added_file)
        added = added[added["enwiki_title"].notna()]
        titles = sorted(set(added["enwiki_title"]))
        for number, group in enumerate(ledger.groups(out_dir / "added_batch_ledger.json", titles)):
            download_articles(group, out_dir, ledger.prefix("added_batch", number))
        with_article = pd.concat([with_article, added])

    report = summarise(out_dir, set(with_article["qid"]), with_article["enwiki_title"].nunique())
    (out_dir / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
