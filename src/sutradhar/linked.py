"""Phase 3: what each page linked from the parsed tables is, according to Wikidata.

The parser stores links as page titles; ``parse.links`` turns them into Wikidata
ids. This step asks Wikidata what those ids are (a person, a film, a novel, a
language) and writes ``data/clean/<run>/linked_item.parquet``. The final tables
use it to keep only people as cast, and to pick the real source work out of the
links that follow a remake statement.
"""

from __future__ import annotations

import json
import logging
import re

import pandas as pd

from . import config, ledger, seed
from .lists import _fetch_grouped
from .wikidata import run_query, values_clause

log = logging.getLogger(__name__)

HUMAN_QID = "Q5"
WORK_CLASS_QID = "Q17537576"       # "creative work": novels, plays, series, films, ...
BATCH_SIZE = 400
IMDB_NAME_ID = re.compile(r"^nm\d+$")


def creative_works(qids: list[str], cache_dir) -> set[str]:
    """Which of ``qids`` are an instance of "creative work" or of any subclass of it.

    Asked per batch of items: the full list of subclasses is too large for one query.
    """
    works: set[str] = set()
    for number, group in enumerate(ledger.groups(cache_dir / "linkedwork_ledger.json", qids)):
        base = ledger.prefix("linkedwork", number)
        for start in range(0, len(group), BATCH_SIZE):
            query = (f"SELECT DISTINCT ?f WHERE {{ {values_clause('f', group[start:start + BATCH_SIZE])} "
                     f"?f wdt:{config.P_INSTANCE_OF} ?t . ?t wdt:P279* wd:{WORK_CLASS_QID} . "
                     # Without this hint the service walks down from "creative work" and times out.
                     'hint:Prior hint:gearing "forward" . }')
            works.update(row["f"] for row in run_query(f"{base}_{start // BATCH_SIZE:03d}", query, cache_dir))
    return works


def describe(run_id: str) -> dict:
    clean_dir = config.CLEAN_DIR / run_id
    cache_dir = config.RAW_WIKIDATA_DIR / run_id
    film_classes = {row["v"] for row in run_query("film_classes", "", cache_dir)}      # cached by the seed step

    lookup = pd.read_parquet(clean_dir / "link_lookup.parquet")
    qids = sorted(set(lookup["qid"].dropna()), key=lambda q: int(q[1:]))
    attrs = _fetch_grouped(qids, seed.DETAIL_ATTRIBUTES, "linked", cache_dir, BATCH_SIZE)
    table = seed.build_item_table(set(qids), attrs)
    name_ids = {row["f"]: row["v"] for row in sorted(attrs["imdb"], key=lambda row: row["v"], reverse=True)
                if IMDB_NAME_ID.match(row["v"])}
    table["imdb_name_id"] = table["qid"].map(name_ids)          # ``imdb_id`` holds title ids (tt...) only
    types = table["type_qids"].map(set)
    table["is_human"] = types.map(lambda t: HUMAN_QID in t)
    table["is_film"] = types.map(lambda t: bool(t & film_classes))
    table["is_work"] = table["qid"].isin(creative_works(qids, cache_dir))
    table.to_parquet(clean_dir / "linked_item.parquet", index=False)

    report = {"linked_items": len(table), "people": int(table["is_human"].sum()),
              "films": int(table["is_film"].sum()),
              "other_creative_works": int((table["is_work"] & ~table["is_film"]).sum()),
              "with_no_type_on_wikidata": int((table["type_qids"].str.len() == 0).sum())}
    (clean_dir / "linked_item_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
