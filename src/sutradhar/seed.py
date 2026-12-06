"""Phase 1: build the seed list of Indian films from Wikidata.

Outputs, under ``data/seed/<run>/``:

* ``films_seed.parquet``          one row per Indian film
* ``derivation_links_seed.parquet`` "film X is based on work Y" edges
* ``foreign_films_seed.parquet``  light records for non-Indian source films
* ``coverage.json``               counts used to judge completeness

Query strategy: asking Wikidata "is this a film?" through the subclass tree is
slow (about 40 s), so each attribute is fetched for *everything* whose country
of origin is Indian (fast), and the film filter is applied locally.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from sutradhar import config
from sutradhar.wikidata import run_query, values_clause

log = logging.getLogger(__name__)

IMDB_TITLE_ID = re.compile(r"^tt\d+$")
LABEL_LANGUAGE_PREFERENCE = ["en", "mul", "en-in", "en-gb"]
VALUES_BATCH_SIZE = 300

# Graph patterns that bind ?v (and optionally ?vLabel) for an item ?f.
_LABELLED = '?f wdt:{prop} ?v . OPTIONAL {{ ?v rdfs:label ?vLabel . FILTER(LANG(?vLabel) = "en") }}'
PAIR_PATTERNS = {
    "types": f"?f wdt:{config.P_INSTANCE_OF} ?v .",
    # Wikidata stores many titles once under "mul" (all languages) with no "en" copy.
    "label": '?f rdfs:label ?v . BIND(LANG(?v) AS ?vLang) FILTER(?vLang IN ("en", "mul", "en-gb", "en-in"))',
    "label_any": "?f rdfs:label ?v . BIND(LANG(?v) AS ?vLang)",          # for items with no English label
    "language": _LABELLED.format(prop=config.P_ORIGINAL_LANGUAGE),
    "country": _LABELLED.format(prop=config.P_COUNTRY_OF_ORIGIN),
    "imdb": f"?f wdt:{config.P_IMDB_ID} ?v .",
    "enwiki": "?a schema:about ?f ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?v .",
    "based_on": f"?f wdt:{config.P_BASED_ON} ?v .",
    "derivative_out": f"?f wdt:{config.P_DERIVATIVE_WORK} ?v .",
    "derivative_in": f"?v wdt:{config.P_DERIVATIVE_WORK} ?f .",
}
DETAIL_ATTRIBUTES = ["types", "label", "language", "country", "imdb", "year"]

NOT_A_FILM_PAGE = re.compile(r"^Lists? of ")       # Wikidata types a few list pages as films

Rows = list[dict[str, str]]


def dataset_films(run_id: str) -> pd.DataFrame:
    """Every film in the dataset: the Wikidata seed plus the films added from Wikipedia's lists."""
    seed_dir = config.SEED_DIR / run_id
    films = pd.concat([pd.read_parquet(seed_dir / "films_seed.parquet"),
                       pd.read_parquet(seed_dir / "films_added_from_lists.parquet")]).drop_duplicates("qid")
    is_list_page = films["enwiki_title"].fillna("").str.contains(NOT_A_FILM_PAGE)
    return films[~is_list_page].reset_index(drop=True)


# --------------------------------------------------------------------------
# Inclusion rule
# --------------------------------------------------------------------------

def is_indian_film(type_qids: set[str], country_qids: set[str], film_classes: set[str]) -> bool:
    """Decide whether a Wikidata item belongs in the Indian film seed list.

    The caller only passes items that already have at least one Indian country
    of origin (see ``config.INDIAN_COUNTRY_QIDS``).

    Args:
        type_qids: the item's "instance of" values, e.g. {"Q11424"} for film,
            {"Q24862"} for short film, {"Q506240"} for television film.
        country_qids: every country of origin on the item, Indian or not.
        film_classes: all QIDs that are "film" or a subclass of it.

    TODO(you): this baseline keeps anything that is some kind of film. Decide
    whether to tighten it, for example:
      * co-productions: keep a film whose countries are {India, USA}? What if
        India is one of five countries?
      * kinds: keep short films, documentaries, television films, film series?
    """
    return bool(type_qids & film_classes)


# --------------------------------------------------------------------------
# Query building and fetching
# --------------------------------------------------------------------------

def indian_scope() -> str:
    countries = values_clause("c", sorted(config.INDIAN_COUNTRY_QIDS))
    return f"{countries} ?f wdt:{config.P_COUNTRY_OF_ORIGIN} ?c ."


def build_query(scope: str, attribute: str) -> str:
    if attribute == "year":
        return (f"SELECT ?f (MIN(YEAR(?d)) AS ?v) WHERE {{ {scope} "
                f"?f wdt:{config.P_PUBLICATION_DATE} ?d . }} GROUP BY ?f")
    return f"SELECT DISTINCT ?f ?v ?vLabel ?vLang WHERE {{ {scope} {PAIR_PATTERNS[attribute]} }}"


def fetch_for_items(qids: list[str], attributes: list[str], prefix: str, cache_dir: Path,
                    batch_size: int = VALUES_BATCH_SIZE) -> dict[str, Rows]:
    """Fetch attributes for an explicit list of items, in VALUES batches."""
    results: dict[str, Rows] = {attribute: [] for attribute in attributes}
    for start in range(0, len(qids), batch_size):
        scope = values_clause("f", qids[start:start + batch_size])
        batch_number = start // batch_size
        for attribute in attributes:
            name = f"{prefix}_{attribute}_{batch_number:03d}"
            results[attribute] += run_query(name, build_query(scope, attribute), cache_dir)
    return results


# --------------------------------------------------------------------------
# Pure transforms (no network; unit tested)
# --------------------------------------------------------------------------

def collect(rows: Rows) -> dict[str, set[str]]:
    """Group ``?f ?v`` rows into ``{f: {v, ...}}``."""
    grouped: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if "f" in row and "v" in row:
            grouped[row["f"]].add(row["v"])
    return grouped


def label_map(rows: Rows) -> dict[str, str]:
    """Map value QID to its English label, falling back to the QID itself."""
    return {row["v"]: row.get("vLabel", row["v"]) for row in rows if "v" in row}


def pick_titles(rows: Rows) -> dict[str, str]:
    """Choose one title per item, preferring English over the "mul" default label."""
    rank = {lang: position for position, lang in enumerate(LABEL_LANGUAGE_PREFERENCE)}
    best: dict[str, tuple[int, str]] = {}
    for row in rows:
        candidate = (rank.get(row.get("vLang", ""), len(rank)), row["v"])
        if row["f"] not in best or candidate < best[row["f"]]:
            best[row["f"]] = candidate
    return {qid: title for qid, (_, title) in best.items()}


def first_year(years: set[str]) -> int | None:
    valid = [int(y) for y in years if re.fullmatch(r"\d{4}", y)]
    return min(valid) if valid else None


def pick_imdb_id(values: set[str]) -> str | None:
    title_ids = sorted(v for v in values if IMDB_TITLE_ID.match(v))
    return title_ids[0] if title_ids else None


def build_item_table(qids: set[str], attrs: dict[str, Rows]) -> pd.DataFrame:
    """Assemble one row per item from the per-attribute query results."""
    types = collect(attrs["types"])
    titles = pick_titles(attrs["label"])
    languages = collect(attrs["language"])
    countries = collect(attrs["country"])
    imdb = collect(attrs["imdb"])
    years = collect(attrs["year"])
    enwiki = collect(attrs.get("enwiki", []))
    language_names = label_map(attrs["language"])
    country_names = label_map(attrs["country"])

    records = []
    for qid in sorted(qids, key=lambda q: int(q[1:])):
        language_qids = sorted(languages.get(qid, ()))
        country_qids = sorted(countries.get(qid, ()))
        records.append({
            "qid": qid,
            "title_en": titles.get(qid),
            "year": first_year(years.get(qid, set())),
            "language_qids": language_qids,
            "languages": [language_names[q] for q in language_qids],
            "country_qids": country_qids,
            "countries": [country_names[q] for q in country_qids],
            "imdb_id": pick_imdb_id(imdb.get(qid, set())),
            "enwiki_title": min(enwiki[qid]) if enwiki.get(qid) else None,
            "type_qids": sorted(types.get(qid, ())),
        })
    table = pd.DataFrame.from_records(records)
    table["year"] = table["year"].astype("Int64")
    return table


def build_edges(attrs: dict[str, Rows], film_qids: set[str]) -> set[tuple[str, str, str]]:
    """Return (derived_qid, source_qid, evidence) edges whose derived side is an Indian film."""
    edges = set()
    for row in attrs["based_on"]:
        edges.add((row["f"], row["v"], f"wikidata:{config.P_BASED_ON}"))
    for row in attrs["derivative_out"]:      # ?f has derivative ?v  =>  v is based on f
        edges.add((row["v"], row["f"], f"wikidata:{config.P_DERIVATIVE_WORK}"))
    for row in attrs["derivative_in"]:       # ?v has derivative ?f  =>  f is based on v
        edges.add((row["f"], row["v"], f"wikidata:{config.P_DERIVATIVE_WORK}"))
    return {edge for edge in edges if edge[0] in film_qids and edge[0] != edge[1]}


def coverage_report(films: pd.DataFrame, links: pd.DataFrame, foreign: pd.DataFrame) -> dict:
    total = len(films)
    language_counts = Counter(lang for langs in films["languages"] for lang in langs)
    decades = (films["year"].dropna().astype(int) // 10 * 10).value_counts().sort_index()
    return {
        "films": total,
        "with_enwiki_article": int(films["enwiki_title"].notna().sum()),
        "with_imdb_id": int(films["imdb_id"].notna().sum()),
        "with_year": int(films["year"].notna().sum()),
        "with_language": int((films["languages"].str.len() > 0).sum()),
        "with_non_indian_co_country": int(
            films["country_qids"].map(lambda qs: any(q not in config.INDIAN_COUNTRY_QIDS for q in qs)).sum()),
        "top_languages": dict(language_counts.most_common(15)),
        "films_by_decade": {str(decade): int(count) for decade, count in decades.items()},
        "derivation_links": len(links),
        "links_to_a_film": int(links["source_is_film"].sum()) if len(links) else 0,
        "links_to_indian_film": int(links["source_is_indian_film"].sum()) if len(links) else 0,
        "foreign_source_films": len(foreign),
    }


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def build_seed(run_id: str) -> dict:
    cache_dir = config.RAW_WIKIDATA_DIR / run_id
    out_dir = config.SEED_DIR / run_id

    film_classes = {row["v"] for row in run_query(
        "film_classes", f"SELECT ?v WHERE {{ ?v wdt:P279* wd:{config.FILM_CLASS_QID} }}", cache_dir)}
    log.info("film classes: %d", len(film_classes))

    scope = indian_scope()
    attributes = [*PAIR_PATTERNS, "year"]
    attrs = {a: run_query(f"indian_{a}", build_query(scope, a), cache_dir) for a in attributes}

    types = collect(attrs["types"])
    countries = collect(attrs["country"])
    film_qids = {qid for qid, type_qids in types.items()
                 if is_indian_film(type_qids, countries.get(qid, set()), film_classes)}
    log.info("Indian films: %d (of %d Indian-origin items)", len(film_qids), len(types))
    films = build_item_table(film_qids, attrs)

    edges = build_edges(attrs, film_qids)
    outside_sources = sorted({source for _, source, _ in edges} - film_qids, key=lambda q: int(q[1:]))
    log.info("derivation edges: %d, sources outside the seed: %d", len(edges), len(outside_sources))
    source_attrs = fetch_for_items(outside_sources, DETAIL_ATTRIBUTES, "source", cache_dir)
    source_types = collect(source_attrs["types"])
    foreign_film_qids = {q for q in outside_sources if source_types.get(q, set()) & film_classes}
    sources = build_item_table(set(outside_sources), source_attrs) if outside_sources else pd.DataFrame(
        columns=["qid", "title_en"])
    foreign = sources[sources["qid"].isin(foreign_film_qids)].drop(columns=["enwiki_title"], errors="ignore")

    titles = {**dict(zip(sources["qid"], sources["title_en"])), **dict(zip(films["qid"], films["title_en"]))}
    links = pd.DataFrame.from_records(
        [{
            "derived_qid": derived,
            "source_qid": source,
            "source_title": titles.get(source),
            "source_is_film": source in film_qids or source in foreign_film_qids,
            "source_is_indian_film": source in film_qids,
            "evidence": evidence,
        } for derived, source, evidence in sorted(edges)],
        columns=["derived_qid", "source_qid", "source_title", "source_is_film",
                 "source_is_indian_film", "evidence"],
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    films.to_parquet(out_dir / "films_seed.parquet", index=False)
    links.to_parquet(out_dir / "derivation_links_seed.parquet", index=False)
    foreign.to_parquet(out_dir / "foreign_films_seed.parquet", index=False)
    report = {"run_id": run_id, **coverage_report(films, links, foreign)}
    (out_dir / "coverage.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Indian film seed list from Wikidata.")
    parser.add_argument("--run", default=dt.date.today().isoformat(),
                        help="run id (default: today's date); reuses cached raw data for that id")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run):
        parser.error("--run may contain only letters, digits, '-' and '_'")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(build_seed(args.run), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
