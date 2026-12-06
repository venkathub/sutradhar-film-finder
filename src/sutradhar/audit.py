"""Phase 3 check: do the clean tables hold together, and do the sources agree?

Two kinds of measurement, both over every row rather than a sample:

* **Structure** - keys are unique, every credit points at a film and a person
  that exist, no text still holds wiki markup, no film lacks a title.
* **Agreement** - where two sources describe the same thing (a release year,
  a director, the lead actors), how often they say the same. A low figure
  means either the sources differ or the merge failed to see they agree.

Writes ``data/clean/<run>/audit_report.json``. Run with ``sutradhar-build audit``.
"""

from __future__ import annotations

import json
import re

import pandas as pd

from . import config

MARKUP = re.compile(r"\{\{|\}\}|\[\[|\]\]|<ref|</?[a-z]+[ >]|'''|\{\||\|\}|&nbsp;|\[http")
ROLE_IN_NAME = re.compile(r"\s+as\s+|\(|\)|:|\s+in\s+(?:the\s+)?song\b", re.IGNORECASE)
LEAD_ACTORS = 3


def share(flags: pd.Series) -> float | None:
    """Fraction of True values, to four places; None for an empty series."""
    return round(float(flags.mean()), 4) if len(flags) else None


def year_agreement(first: pd.Series, second: pd.Series) -> dict:
    both = first.notna() & second.notna()
    gap = (first[both].astype(float) - second[both].astype(float)).abs()
    return {"films_with_both": int(both.sum()), "same_year": share(gap == 0), "within_one_year": share(gap <= 1)}


def sources_meet(credits: pd.DataFrame, first: str, second: str) -> dict:
    """Of films credited by both sources, the share where at least one credit carries both."""
    has_first = credits["sources"].str.contains(first)
    has_second = credits["sources"].str.contains(second)
    films = set(credits.loc[has_first, "movie_qid"]) & set(credits.loc[has_second, "movie_qid"])
    met = set(credits.loc[has_first & has_second, "movie_qid"])
    return {"films_with_both": len(films), "share_a_credit": round(len(met & films) / len(films), 4) if films else None}


def lead_actor_agreement(movie: pd.DataFrame, cast: pd.DataFrame, principal: pd.DataFrame, person: pd.DataFrame) -> dict:
    """How many of IMDb's first three billed actors ended up on the same credit as a Wikipedia cast entry."""
    actors = principal[principal["category"].isin(["actor", "actress"])].copy()
    actors["ordering"] = pd.to_numeric(actors["ordering"])
    lead = actors.sort_values("ordering").groupby("tconst").head(LEAD_ACTORS)
    film_of = movie.dropna(subset=["imdb_id"]).drop_duplicates("imdb_id", keep=False).set_index("imdb_id")["qid"]
    lead = lead.assign(movie_qid=lead["tconst"].map(film_of)).dropna(subset=["movie_qid"])
    lead = lead[lead["movie_qid"].isin(set(cast.loc[cast["sources"].str.contains("wikipedia"), "movie_qid"]))]
    from_imdb = cast[cast["sources"].str.contains("imdb")]
    sources_of = dict(zip(zip(from_imdb["movie_qid"], from_imdb["person_id"]), from_imdb["sources"]))
    known = person.dropna(subset=["imdb_id"]).drop_duplicates("imdb_id").set_index("imdb_id")["person_id"].to_dict()
    found = [sources_of.get((film, known.get(name_id, "imdb:" + name_id)), "")
             for film, name_id in zip(lead["movie_qid"], lead["nconst"])]
    merged = pd.Series(["wikipedia" in sources for sources in found], index=lead.index)
    per_film = merged.groupby(lead["movie_qid"]).mean()
    return {"lead_actors": len(lead), "on_a_wikipedia_credit": share(merged), "films": len(per_film),
            "films_with_all_leads_matched": share(per_film == 1), "films_with_no_lead_matched": share(per_film == 0)}


def run(run_id: str) -> dict:
    clean_dir = config.CLEAN_DIR / run_id

    def read(name: str) -> pd.DataFrame:
        return pd.read_parquet(clean_dir / f"{name}.parquet")

    movie, plot, person, cast, crew = (read(name) for name in ("movie", "plot", "person", "cast_credit", "crew_credit"))
    links, article, imdb_title = read("derivation_link"), read("article"), read("imdb_title")
    film_qids, person_ids = set(movie["qid"]), set(person["person_id"])

    def leftover(texts: pd.Series) -> int:
        return int(texts.dropna().str.contains(MARKUP).sum())

    structure = {
        "films": len(movie),
        "films_with_no_title": int(movie["title"].isna().sum()),
        "duplicate_film_ids": int(movie["qid"].duplicated().sum()),
        "duplicate_person_ids": int(person["person_id"].duplicated().sum()),
        "credits_for_a_film_not_in_movie": int((~cast["movie_qid"].isin(film_qids)).sum()
                                               + (~crew["movie_qid"].isin(film_qids)).sum()),
        "credits_for_a_person_not_in_person": int(
            (~cast["person_id"].dropna().isin(person_ids)).sum() + (~crew["person_id"].dropna().isin(person_ids)).sum()),
        "one_person_twice_in_a_film_cast": int(cast.dropna(subset=["person_id"]).duplicated(["movie_qid", "person_id"]).sum()),
        "one_name_twice_in_a_film_cast": int(cast.duplicated(["movie_qid", "person_name"]).sum()),
        "people_sharing_an_imdb_id": int(person["imdb_id"].dropna().duplicated().sum()),
        "credits_with_no_name": int(cast["person_name"].isna().sum() + crew["person_name"].isna().sum()),
        "cast_names_that_still_hold_a_role_or_note": int(cast["person_name"].fillna("").str.contains(ROLE_IN_NAME).sum()),
        "links_from_a_film_to_itself": int((links["derived_qid"] == links["source_qid"]).sum()),
        "plots_not_in_movie": int((~plot["qid"].isin(film_qids)).sum()),
        "text_with_wiki_markup": {
            "plot": leftover(plot["plot_text"]), "lead": leftover(plot["lead_text"]),
            "character": leftover(cast["character_name"]), "cast_name": leftover(cast["person_name"]),
            "crew_name": leftover(crew["person_name"])},
    }

    by_qid = movie.set_index("qid")
    infobox_year = article.set_index("qid")["infobox_year"].reindex(by_qid.index)
    imdb_year = pd.to_numeric(by_qid["imdb_id"].map(imdb_title.set_index("tconst")["startYear"]), errors="coerce")
    wikidata_year = by_qid["year"].where(by_qid["year_source"] == "wikidata")
    remakes = links[(links["relation"] == "remake") & links["derived_in_dataset"] & links["source_in_dataset"]]
    dated = remakes.dropna(subset=["source_year", "derived_year"])
    pairs = set(zip(links["derived_qid"], links["source_qid"]))
    agreement = {
        "year_wikidata_vs_infobox": year_agreement(wikidata_year, infobox_year),
        "year_wikidata_vs_imdb": year_agreement(wikidata_year, imdb_year),
        "year_infobox_vs_imdb": year_agreement(infobox_year, imdb_year),
        "director_wikipedia_vs_imdb": sources_meet(crew[crew["role"] == "director"], "wikipedia", "imdb"),
        "director_wikipedia_vs_wikidata": sources_meet(crew[crew["role"] == "director"], "wikipedia", "wikidata"),
        "lead_actors_imdb_vs_wikipedia": lead_actor_agreement(movie, cast, read("imdb_principal"), person),
        "remakes_between_dataset_films": {
            "links": len(remakes), "with_both_years": len(dated),
            "source_not_later_than_remake": share(dated["source_year"] <= dated["derived_year"]),
            "pairs_stated_in_both_directions": sum((source, derived) in pairs for derived, source in pairs) // 2},
    }
    report = {"run_id": run_id, "structure": structure, "agreement": agreement}
    (clean_dir / "audit_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
