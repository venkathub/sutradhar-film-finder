"""Phase 3: director, cast and genre for films that exist only as a row on a list page.

A title-only film has no article, so the list row is all Wikipedia says about
it. This reads the other cells of that row from the list wikitext saved in
Phase 2L and writes ``data/clean/<run>/``:

- ``title_only_film.parquet``    one row per distinct title-only film, with the lists naming it
- ``title_only_credit.parquet``  its directors and cast as written on the list

Rows often begin with a shared month or day cell, so cells are located by
their distance from the title cell, not by counting from the row's start.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import NamedTuple

import pandas as pd

from . import config, parse, wikipedia
from . import lists as ls

COLUMN_HEADINGS = {
    "director": re.compile(r"\bdirect", re.IGNORECASE),
    "cast": re.compile(r"\b(cast|starring|stars?|actors?|lead)\b", re.IGNORECASE),
    "genre": re.compile(r"\bgenre", re.IGNORECASE),
}


class RowCredits(NamedTuple):
    label: str                       # the film title as shown
    directors: list[parse.Person]
    cast: list[parse.Person]
    genre: str | None


def table_credits(table: str) -> list[RowCredits]:
    """Credits of each film row in one list table that has a recognisable heading row."""
    rows = ls.ROW_SEPARATOR.split(table)
    headings: list[str] = []
    for row in rows:
        headings = [ls.clean_markup(cell) for cell in ls._cells(row, "!")]
        if any(ls.TITLE_HEADING.search(heading) for heading in headings):
            break
    else:
        return []
    title_column = next(index for index, heading in enumerate(headings) if ls.TITLE_HEADING.search(heading))
    offsets = {}
    for name, pattern in COLUMN_HEADINGS.items():
        columns = [index for index, heading in enumerate(headings) if pattern.search(heading) and index != title_column]
        if columns:
            offsets[name] = columns[0] - title_column

    found = []
    for row in rows:
        cells = ls._cells(row, "|")
        if not cells or "colspan" in row:
            continue
        italic_cells = [index for index, cell in enumerate(cells) if ls.ITALIC.search(cell.replace("'''", ""))]
        if italic_cells:
            title_cell = italic_cells[0]
            title = ls._title_from(ls.ITALIC.search(cells[title_cell].replace("'''", "")).group(1).strip())
        elif "rowspan" not in table and title_column < len(cells):
            title_cell = title_column
            title = ls._title_from(ls.clean_markup(cells[title_cell]))
        else:
            continue
        if not title:
            continue

        def cell(name: str) -> str:
            index = title_cell + offsets[name] if name in offsets else -1
            return cells[index] if 0 <= index < len(cells) else ""

        genre = ls.clean_markup(re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", cell("genre"))) or None
        found.append(RowCredits(title[0], parse.split_people(cell("director")), parse.split_people(cell("cast")), genre))
    return found


def film_key(title: str, language: str | None, year: int | None) -> str:
    """Identifier for a film known only by title: stable across runs, not a Wikidata id."""
    text = f"{ls.clean_markup(title).casefold().strip()}|{language or ''}|{year or ''}"
    return "list:" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def title_only(run_id: str) -> dict:
    raw_dir = config.RAW_WIKIPEDIA_LISTS_DIR / run_id
    out_dir = config.CLEAN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = pd.read_parquet(config.SEED_DIR / run_id / "list_only_entries.parquet")
    wanted_lists = set(entries["list_title"])

    credits: dict[tuple[str, str], RowCredits] = {}
    for batch_file in sorted(raw_dir.glob("pages_*.json.gz")):
        for page in wikipedia.iter_pages(batch_file):
            if page["title"] not in wanted_lists or not page["wikitext"]:
                continue
            for table in ls.TABLE.findall(page["wikitext"]):
                for row in table_credits(table):
                    credits.setdefault((page["title"], row.label), row)

    # The film's year: the one shown with the entry, else the list's own when it covers a single year.
    def entry_year(row) -> int | None:
        if pd.notna(row.entry_year):
            return int(row.entry_year)
        years = ls.list_year_range(row.list_title)
        return years[0] if years and years[0] == years[1] else None

    entries["film_year"] = [entry_year(row) for row in entries.itertuples()]
    entries["film_id"] = [film_key(row.title, row.language, row.film_year) for row in entries.itertuples()]

    film_rows, credit_rows = [], []
    for film_id, group in entries.groupby("film_id", sort=False):
        first = group.iloc[0]
        rows = [credits[key] for key in zip(group["list_title"], group["title"]) if key in credits]
        directors = {person.name.casefold(): person for row in rows for person in row.directors}
        cast = {person.name.casefold(): person for row in rows for person in row.cast}
        genres = sorted({row.genre for row in rows if row.genre})
        film_rows.append({
            "film_id": film_id, "title": first["title"], "language": first["language"],
            "year": first["film_year"], "listed_on": sorted(set(group["list_title"])),
            "list_mixes_countries": bool(group["list_mixes_countries"].any()),
            "possible_article": next((value for value in group["possible_article"] if value), None),
            "genre": genres[0] if genres else None, "row_read": bool(rows),
            "directors": len(directors), "cast_members": len(cast),
        })
        for role, people in (("director", directors), ("cast", cast)):
            for order, person in enumerate(people.values(), 1):
                credit_rows.append({"film_id": film_id, "role": role, "billing_order": order,
                                    "name": person.name, "link": person.link})

    film_table = pd.DataFrame.from_records(film_rows)
    film_table["year"] = film_table["year"].astype("Int64")
    credit_table = pd.DataFrame.from_records(credit_rows)
    film_table.to_parquet(out_dir / "title_only_film.parquet", index=False)
    credit_table.to_parquet(out_dir / "title_only_credit.parquet", index=False)
    report = {
        "title_only_rows": len(entries),
        "distinct_title_only_films": len(film_table),
        "with_year": int(film_table["year"].notna().sum()),
        "with_language": int(film_table["language"].notna().sum()),
        "row_read_from_a_table": int(film_table["row_read"].sum()),
        "with_director": int((film_table["directors"] > 0).sum()),
        "with_cast": int((film_table["cast_members"] > 0).sum()),
        "with_genre": int(film_table["genre"].notna().sum()),
        "credit_rows": len(credit_table),
        "credit_rows_linked_to_a_person_page": int(credit_table["link"].notna().sum()),
        "on_mixed_country_lists": int(film_table["list_mixes_countries"].sum()),
    }
    (out_dir / "title_only_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
