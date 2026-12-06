"""Phase 2L: reconcile the seed against Wikipedia's "Lists of Indian films".

``crawl``   walks the root page and every Indian film list it leads to, saving
            each list's outgoing links (with Wikidata ids) and its wikitext.
``resolve`` works out which linked pages are films, which of those are missing
            from the seed, and which list rows name a film with no article.

Whether a linked page is a film is decided by Wikidata's type, not by how the
list is formatted. Entries without a usable link are found from the wikitext,
in this order: the first italic text in a table row; otherwise the cell under
the table's "Title" / "Film" / "Movie name" heading; and, outside tables, the
first italic text or leading link of each bulleted or numbered item.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import logging
import re
import time
import urllib.parse
from collections import Counter
from typing import NamedTuple
from pathlib import Path

import pandas as pd

from sutradhar import config, ledger, seed, wikipedia
from sutradhar.http import FetchError, post_json
from sutradhar.wikidata import run_query

log = logging.getLogger(__name__)

ROOT_LIST = "Lists of Indian films"
MAX_DEPTH = 3
POLITE_PAUSE_SECONDS = 0.3
TYPE_BATCH_SIZE = 500

LIST_TITLE = re.compile(r"^Lists? of .*\bfilms?\b", re.IGNORECASE)
# The root page also links every other country's lists through a navigation
# box, so a list is followed only if its title names India or an Indian
# language or film industry, and no neighbouring country.
INDIAN_MARKERS = re.compile(
    r"\b(India|Indian|Assamese|Badaga|Bengali|Bhojpuri|Bodo|Bollywood|Chhattisgarhi|Deccani|Dogri|"
    r"Garhwali|Gujarati|Haryanvi|Hindi|Hyderabadi|Kannada|Kashmiri|Khasi|Kodava|Kokborok|Kollywood|"
    r"Konkani|Kumaoni|Maithili|Malayalam|Manipuri|Marathi|Meitei|Mollywood|Nagpuri|Odia|Ollywood|"
    r"Punjabi|Rajasthani|Sandalwood|Sanskrit|Santali|Sindhi|Tamil|Telugu|Tollywood|Tulu|Urdu)\b")
FOREIGN_MARKERS = re.compile(r"\b(Pakistani|Sri Lankan|Bangladeshi|Nepalese|Malaysian|Singaporean)\b")
LIST_LANGUAGE_YEAR = re.compile(
    r"^Lists? of (?:Indian )?(?P<language>[A-Z][\w-]*?)(?:-language)? films"
    r"(?: (?:of|before|of the) (?P<year>\d{4})s?)?")

TABLE = re.compile(r"\{\|.*?\n\|\}", re.DOTALL)
ROW_SEPARATOR = re.compile(r"^\|-.*$", re.MULTILINE)
ITALIC = re.compile(r"(?<!')''(?!')(.+?)(?<!')''(?!')")
WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]*))?\]\]")
HEADING = re.compile(r"^==+\s*(.*?)\s*==+\s*$", re.MULTILINE)
NON_FILM_SECTIONS = re.compile(r"see also|references|external links|notes|further reading|sources|bibliography",
                               re.IGNORECASE)
LIST_ITEM = re.compile(r"^[*#](?![*#:])\s*(.+)$", re.MULTILINE)      # top-level items only
TITLE_HEADING = re.compile(r"\b(title|film|movie|name)\b", re.IGNORECASE)
REFERENCE = re.compile(r"<ref[^>]*?/>|<ref.*?</ref>", re.DOTALL | re.IGNORECASE)
TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
HTML_TAG = re.compile(r"<[^>]+>")
DATE_OR_NUMBER = re.compile(
    r"^[\d\s.,/–-]*((January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?[\d\s.,/–-]*)*$", re.IGNORECASE)
TRAILING_DATE = re.compile(r"\s*[-–(]\s*\(?\d[\d\s./-]*\)?\s*$")
MAX_PLAIN_ITEM_LENGTH = 60
MAX_PLAIN_ITEM_WORDS = 8
# Lists about something other than individual films; their bare-text items are
# people, festivals or series names, so only italic or linked entries are kept.
NOT_A_LIST_OF_FILMS = re.compile(r"\b(famil(y|ies)|festivals?|series|winners|nominees|studios|submissions)\b",
                                 re.IGNORECASE)
YEAR = re.compile(r"(?<!\d)(1[89]\d\d|20[0-3]\d)(?!\d)")
YEAR_IN_BRACKETS = re.compile(r"\((1[89]\d\d|20[0-3]\d)\)")
# The list's language as written in article names and on Wikidata.
LANGUAGE_IN_TITLES = {"Odia": ["Odia", "Oriya"], "Meitei": ["Manipuri", "Meitei"], "Hyderabadi": ["Hyderabadi", "Deccani"]}
LANGUAGE_ON_WIKIDATA = {
    "Bengali": {"Bangla", "Bengali"}, "Hindi": {"Hindi", "Hindustani", "Urdu"}, "Urdu": {"Urdu", "Hindustani", "Hindi"},
    "Odia": {"Odia", "Sambalpuri"}, "Meitei": {"Meitei", "Manipuri"}, "Hyderabadi": {"Urdu", "Hindi", "Telugu"},
}
YEAR_TOLERANCE = 1          # release year and production year often differ by one
# What a film's own article says about it, read from its categories.
ARTICLE_YEAR = re.compile(r"\[\[Category:\s*(1[89]\d\d|20[0-3]\d) films\s*[\]|]")
ARTICLE_LANGUAGE = re.compile(r"\[\[Category:[^\]|]*?([A-Z][a-z]+)-language films")
# A list is "mixed" when this many of the films it links to are foreign: its rows
# without an article (which have no country of their own) may not be Indian films.
MIXED_LIST_MIN_FOREIGN = 5
MIXED_LIST_FOREIGN_SHARE = 0.2
NOT_A_FILM_LINK = re.compile(r"^(Lists? of |Category:|File:|Image:|:)", re.IGNORECASE)


class Entry(NamedTuple):
    """One film named on a list page."""
    label: str              # the title as displayed
    target: str | None      # the linked page title, if the title is a link
    found_by: str           # table_italic | table_column | table_guess | item_italic | item_link | item_text
    year: int | None = None  # the year shown with the entry (year heading, year cell, or "(1995)")


# --------------------------------------------------------------------------
# Pure helpers (unit tested)
# --------------------------------------------------------------------------

def is_indian_list(title: str) -> bool:
    return bool(LIST_TITLE.match(title) and INDIAN_MARKERS.search(title)
                and not FOREIGN_MARKERS.search(title))


def list_language_and_year(title: str) -> tuple[str | None, int | None]:
    match = LIST_LANGUAGE_YEAR.match(title)
    if not match or match["language"] in {"Indian", "India"}:
        year = re.search(r"\b(\d{4})s?\b", title)
        return None, int(year.group(1)) if year else None
    return match["language"], int(match["year"]) if match["year"] else None


def normalise_title(target: str) -> str:
    """Turn a wikilink target into the form Wikipedia uses for page titles."""
    cleaned = " ".join(target.replace("_", " ").split())
    return cleaned[:1].upper() + cleaned[1:]


def clean_markup(text: str) -> str:
    """Drop references, templates, HTML tags and bold/italic quotes."""
    text = REFERENCE.sub("", text)
    while TEMPLATE.search(text):
        text = TEMPLATE.sub("", text)
    return re.sub(r"'{2,}", "", HTML_TAG.sub("", text)).strip()


def _title_from(text: str) -> tuple[str, str | None] | None:
    """(label, link target or None) for text expected to hold one film title."""
    link = WIKILINK.search(text)
    if link:
        return (link.group(2) or link.group(1)).strip(), normalise_title(link.group(1))
    if not re.search(r"[\[\]{}<>|]", text) and 1 < len(text) <= 120:
        return text, None
    return None


def _strip_cell_attributes(cell: str) -> str:
    """``style="x" | Title`` -> ``Title``; pipes inside links and templates are kept."""
    masked = re.sub(r"\[\[.*?\]\]|\{\{.*?\}\}", lambda m: "_" * len(m.group()), cell, flags=re.DOTALL)
    pipe = masked.find("|")
    return cell[pipe + 1:] if pipe >= 0 and "=" in masked[:pipe] else cell


def _cells(row: str, marker: str) -> list[str]:
    """Cells of one table row; ``marker`` is ``|`` for data cells, ``!`` for headings."""
    cells: list[str] = []
    for line in row.split("\n"):
        line = line.strip()
        if line.startswith(marker) and not line.startswith(("|+", "|}", "|-")):
            cells.extend(re.split(r"\|\||!!", line[1:]))
        elif cells and not line.startswith(("!", "|")):
            cells[-1] += "\n" + line                       # a cell continued on the next line
    return [_strip_cell_attributes(cell).strip() for cell in cells]


def _table_entries(table: str) -> tuple[list[Entry], int]:
    """Entries of one table, and how many data rows gave no entry."""
    rows = ROW_SEPARATOR.split(table)
    title_column = None
    for row in rows:
        headings = [clean_markup(cell) for cell in _cells(row, "!")]
        matches = [index for index, heading in enumerate(headings) if TITLE_HEADING.search(heading)]
        if matches:
            title_column = matches[0]
            break
    data_rows = [(row, _cells(row, "|")) for row in rows]
    data_rows = [(row, cells, ITALIC.search(row.replace("'''", ""))) for row, cells in data_rows if cells]
    if title_column is None and not any(_cells(row, "!") for row in rows):
        title_column = 0                                    # a table with no heading row at all
    # A leading rowspan cell (a shared year or date) shifts later rows left, so
    # the title column cannot be trusted in tables that use rowspan. There the
    # first cell that is not a date or number is taken, but only in tables that
    # mostly do not italicise titles, where such rows really are films.
    has_rowspan = "rowspan" in table
    mostly_plain = sum(1 for _, _, italic in data_rows if italic) * 2 < len(data_rows)

    entries, unparsed = [], 0
    heading_year = None
    for row, cells, italic in data_rows:
        found = None
        heading_row = "colspan" in row or "'''" in cells[0] and len(cells) == 1
        if heading_row:
            year_match = YEAR.search(clean_markup(" ".join(cells)))
            heading_year = int(year_match.group()) if year_match else heading_year
        row_year = heading_year
        for cell in cells[:2]:                               # a year column
            if re.fullmatch(r"\s*(1[89]\d\d|20[0-3]\d)\s*", clean_markup(cell)):
                row_year = int(clean_markup(cell))
        if italic:
            title = _title_from(italic.group(1).strip())
            found = Entry(*title, "table_italic") if title else None
        elif heading_row or title_column is None:
            pass
        elif not has_rowspan and title_column < len(cells):
            if "'''" not in cells[title_column]:           # a bold cell is a year heading
                title = _title_from(clean_markup(cells[title_column]))
                found = Entry(*title, "table_column") if title else None
        elif has_rowspan and mostly_plain:
            for cell in cells[:title_column + 1]:
                text = clean_markup(cell)
                if text and not DATE_OR_NUMBER.match(text):
                    title = _title_from(text)
                    found = Entry(*title, "table_guess") if title else None
                    break
        if found:
            entries.append(found._replace(year=row_year))
        else:
            unparsed += 1
    return entries, unparsed


def _item_entries(text: str) -> tuple[list[Entry], int]:
    """Entries from bulleted or numbered items outside tables and non-film sections."""
    entries, unparsed = [], 0
    pieces = HEADING.split(text)                 # [intro, heading 1, body 1, heading 2, body 2, ...]
    sections = [("", pieces[0])] + list(zip(pieces[1::2], pieces[2::2]))
    for heading, body in sections:
        if NON_FILM_SECTIONS.search(heading):
            continue
        for item in LIST_ITEM.findall(body):
            italic = ITALIC.search(item.replace("'''", ""))
            cleaned = clean_markup(item)
            plain = TRAILING_DATE.sub("", cleaned)
            bracket_year = YEAR_IN_BRACKETS.search(cleaned)
            item_year = int(bracket_year.group(1)) if bracket_year else None
            leading_link = WIKILINK.match(cleaned)
            if italic and (title := _title_from(italic.group(1).strip())):
                if not (title[1] and NOT_A_FILM_LINK.match(title[1])):
                    entries.append(Entry(*title, "item_italic", item_year))
            elif leading_link:
                if not NOT_A_FILM_LINK.match(leading_link.group(1)):
                    entries.append(Entry(*_title_from(leading_link.group()), "item_link", item_year))
            elif (1 < len(plain) <= MAX_PLAIN_ITEM_LENGTH and not re.search(r"[\[\]{}<>|:]|\. ", plain)
                  and not DATE_OR_NUMBER.match(plain) and not plain.endswith(".")
                  and len(plain.split()) <= MAX_PLAIN_ITEM_WORDS):
                entries.append(Entry(plain, None, "item_text", item_year))     # a bare title, e.g. "Wahang"
            else:
                unparsed += 1
    return entries, unparsed


def extract_entries(wikitext: str) -> tuple[list[Entry], int]:
    """Every film entry on a list page, and the number of rows or items not understood."""
    entries, unparsed = [], 0
    for table in TABLE.findall(wikitext):
        found, missed = _table_entries(table)
        entries += found
        unparsed += missed
    found, missed = _item_entries(TABLE.sub("", wikitext))
    return entries + found, unparsed + missed


def list_year_range(title: str) -> tuple[int, int] | None:
    """Years a list covers: (1995, 1995), (1980, 1989) for a decade, (0, 1949) for "before 1950"."""
    if match := re.search(r"\bof (\d{4})$", title):
        return int(match.group(1)), int(match.group(1))
    if match := re.search(r"\bof the (\d{4})s$", title):
        return int(match.group(1)), int(match.group(1)) + 9
    if match := re.search(r"\bbefore (\d{4})$", title):
        return 0, int(match.group(1)) - 1
    return None


def candidate_titles(label: str, language: str | None, year: int | None) -> list[tuple[str, str]]:
    """Article names a film might have, most specific first, as (title, form)."""
    languages = LANGUAGE_IN_TITLES.get(language, [language]) if language else []
    candidates = []
    if year:
        candidates += [(f"{label} ({year} {name} film)", "year_language") for name in languages]
        candidates.append((f"{label} ({year} film)", "year"))
    candidates += [(f"{label} ({name} film)", "language") for name in languages]
    candidates += [(f"{label} (film)", "film"), (label, "plain")]
    return candidates


def article_evidence(wikitext: str) -> tuple[set[int], set[str]]:
    """Release years and languages a film article states in its categories."""
    return ({int(year) for year in ARTICLE_YEAR.findall(wikitext)}, set(ARTICLE_LANGUAGE.findall(wikitext)))


def accept_title_match(form: str, film_years: set[int], film_languages: set[str],
                       years: tuple[int, int] | None, language: str | None) -> bool:
    """Decide whether an article found by name is the film a list entry means.

    ``film_years`` and ``film_languages`` are everything known about the film,
    from Wikidata and from its article. Titles are reused across years and
    languages, so a bare name is not enough:
    - a name that carries the year is accepted unless the languages disagree;
    - a name that carries the language is accepted unless the years disagree;
    - a bare name (or "X (film)") needs one of the film's years to fit the entry's
      year; on a list that gives no year at all, it needs the language to agree.
    Anything else is reported as a possible article for a person to judge.
    """
    year_fits = years is not None and any(
        years[0] - YEAR_TOLERANCE <= year <= years[1] + YEAR_TOLERANCE for year in film_years)
    year_conflicts = bool(film_years) and years is not None and not year_fits
    wanted_languages = (LANGUAGE_ON_WIKIDATA.get(language, {language})
                        | set(LANGUAGE_IN_TITLES.get(language, []))) if language else set()
    language_matches = bool(film_languages & wanted_languages)
    language_conflicts = bool(film_languages and wanted_languages and not language_matches)
    if form in ("year", "year_language"):
        return not language_conflicts
    if form == "language":
        return not year_conflicts
    if years is None:
        return language_matches
    return year_fits and not language_conflicts


def is_mixed_list(foreign_films: int, indian_films: int) -> bool:
    """Whether a list names enough foreign films that its other rows cannot be assumed Indian."""
    return (foreign_films >= MIXED_LIST_MIN_FOREIGN
            and foreign_films >= MIXED_LIST_FOREIGN_SHARE * (foreign_films + indian_films))


def wikipedia_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"), safe="():,'!")


def is_indian_list_film(country_qids: set[str]) -> bool:
    """Decide whether a film linked from an Indian list joins the dataset.

    Films with an Indian country are already in the seed, so candidates here
    either have no country on Wikidata or only foreign ones. A film with no
    country is assumed Indian because an Indian list links to it; a film with
    only foreign countries is treated as a mention (for example the foreign
    original named in a "remake of" note) and is not added.
    """
    return not country_qids or bool(country_qids & set(config.INDIAN_COUNTRY_QIDS))


# --------------------------------------------------------------------------
# Crawl
# --------------------------------------------------------------------------

def _links_file(links_dir: Path, title: str) -> Path:
    return links_dir / f"{hashlib.sha1(title.encode('utf-8')).hexdigest()[:20]}.json.gz"


def fetch_links(title: str, links_dir: Path) -> list[dict]:
    """Every page linked from ``title``, with Wikidata ids; cached per list page."""
    cache_file = _links_file(links_dir, title)
    if cache_file.exists():
        with gzip.open(cache_file, "rt", encoding="utf-8") as handle:
            return json.load(handle)["responses"]
    params = {
        "action": "query", "format": "json", "formatversion": "2", "maxlag": "5",
        "generator": "links", "gplnamespace": "0", "gpllimit": "max",
        "prop": "pageprops", "ppprop": "wikibase_item", "redirects": "1", "titles": title,
    }
    responses, continuation = [], {}
    for _ in range(wikipedia.MAX_CONTINUATIONS):
        payload = post_json(config.WIKIPEDIA_API_URL, {**params, **continuation}, name=f"links:{title}",
                            should_retry_payload=wikipedia._is_busy)
        if "error" in payload:
            raise FetchError(f"Wikipedia API error for links of '{title}': {payload['error']}")
        responses.append(payload)
        if "continue" not in payload:
            break
        continuation = {key: str(value) for key, value in payload["continue"].items()}
        time.sleep(POLITE_PAUSE_SECONDS)
    else:
        raise FetchError(f"links of '{title}' did not finish")
    tmp_file = cache_file.with_suffix(".tmp")
    with gzip.open(tmp_file, "wt", encoding="utf-8") as handle:
        json.dump({"title": title, "responses": responses}, handle)
    tmp_file.replace(cache_file)
    time.sleep(POLITE_PAUSE_SECONDS)
    return responses


def lookup_titles(titles: set[str], lookup_dir: Path) -> dict[str, dict]:
    """Ask Wikipedia which of ``titles`` exist: {title: {"page", "qid", "missing"}}.

    Stored by title in numbered batch files, so later runs only ask about new titles.
    """
    lookup_dir.mkdir(parents=True, exist_ok=True)
    batch_files = sorted(lookup_dir.glob("lookup_*.json.gz"))
    stored: set[str] = set()
    for batch_file in batch_files:
        with gzip.open(batch_file, "rt", encoding="utf-8") as handle:
            stored.update(json.load(handle)["titles"])
    wanted = sorted(title for title in titles - stored if not re.search(r"[#<>\[\]{}|]", title))
    params = {"action": "query", "format": "json", "formatversion": "2", "maxlag": "5",
              "prop": "pageprops", "ppprop": "wikibase_item", "redirects": "1"}
    batches = list(wikipedia.batched(wanted, wikipedia.TITLES_PER_REQUEST))
    for number, batch in enumerate(batches, len(batch_files)):
        batch_file = lookup_dir / f"lookup_{number:05d}.json.gz"
        payload = post_json(config.WIKIPEDIA_API_URL, {**params, "titles": "|".join(batch)},
                            name=batch_file.stem, should_retry_payload=wikipedia._is_busy)
        if "error" in payload:
            raise FetchError(f"Wikipedia API error for '{batch_file.stem}': {payload['error']}")
        tmp_file = batch_file.with_suffix(".tmp")
        with gzip.open(tmp_file, "wt", encoding="utf-8") as handle:
            json.dump({"titles": batch, "responses": [payload]}, handle)
        tmp_file.replace(batch_file)
        if (number - len(batch_files)) % 50 == 0:
            log.info("lists: title lookup %d of %d", number - len(batch_files) + 1, len(batches))
        time.sleep(POLITE_PAUSE_SECONDS)

    found: dict[str, dict] = {}
    for batch_file in sorted(lookup_dir.glob("lookup_*.json.gz")):
        with gzip.open(batch_file, "rt", encoding="utf-8") as handle:
            batch = json.load(handle)
        pages, _ = linked_pages(batch["responses"])
        normalized, redirects = {}, {}
        for response in batch["responses"]:
            query = response.get("query", {})
            normalized.update({m["from"]: m["to"] for m in query.get("normalized", [])})
            redirects.update({m["from"]: m["to"] for m in query.get("redirects", [])})
        for title in batch["titles"]:
            page_title = normalized.get(title, title)
            page_title = redirects.get(page_title, page_title)
            page = pages.get(page_title)
            if page:
                found[title] = {"page": page_title, "qid": page["qid"], "missing": page["missing"]}
    return found


def fetch_pages(titles: set[str], out_dir: Path, base: str) -> None:
    """Download the wikitext of ``titles`` into ``<base>_NNNNN.json.gz``.

    Stored by title, not by batch position, so a later run that wants more
    pages only downloads the new ones.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stored: set[str] = set()
    batch_files = sorted(out_dir.glob(f"{base}_*.json.gz"))
    for batch_file in batch_files:
        with gzip.open(batch_file, "rt", encoding="utf-8") as handle:
            stored.update(json.load(handle)["titles"])
    wanted = sorted(titles - stored)
    batches = list(wikipedia.batched(wanted, wikipedia.TITLES_PER_REQUEST))
    for number, batch in enumerate(batches, len(batch_files)):
        batch_file = out_dir / f"{base}_{number:05d}.json.gz"
        responses = wikipedia.fetch_batch(batch, name=batch_file.stem)
        tmp_file = batch_file.with_suffix(".tmp")
        with gzip.open(tmp_file, "wt", encoding="utf-8") as handle:
            json.dump({"titles": batch, "responses": responses}, handle)
        tmp_file.replace(batch_file)
        if (number - len(batch_files)) % 10 == 0:
            log.info("lists: %s download %d of %d", base, number - len(batch_files) + 1, len(batches))
        time.sleep(POLITE_PAUSE_SECONDS)


def linked_pages(responses: list[dict]) -> tuple[dict[str, dict], dict[str, str]]:
    """Return ({page title: {"qid", "missing"}}, {link text title: page title})."""
    pages: dict[str, dict] = {}
    aliases: dict[str, str] = {}
    for response in responses:
        query = response.get("query", {})
        for mapping in query.get("normalized", []) + query.get("redirects", []):
            aliases[mapping["from"]] = mapping["to"]
        for page in query.get("pages", []):
            record = pages.setdefault(page["title"], {"qid": None, "missing": False})
            record["missing"] = record["missing"] or bool(page.get("missing") or page.get("invalid"))
            record["qid"] = page.get("pageprops", {}).get("wikibase_item") or record["qid"]
    return pages, aliases


def crawl(run_id: str) -> dict[str, int]:
    """Breadth-first walk from the root list; returns {list title: depth}."""
    raw_dir = config.RAW_WIKIPEDIA_LISTS_DIR / run_id
    links_dir = raw_dir / "links"
    links_dir.mkdir(parents=True, exist_ok=True)

    depths = {ROOT_LIST: 0}
    frontier = [ROOT_LIST]
    for depth in range(1, MAX_DEPTH + 1):
        found = []
        for number, title in enumerate(frontier):
            pages, _ = linked_pages(fetch_links(title, links_dir))
            for linked_title in pages:
                if linked_title not in depths and is_indian_list(linked_title):
                    depths[linked_title] = depth
                    found.append(linked_title)
            if number % 50 == 0:
                log.info("lists: depth %d, page %d of %d", depth - 1, number + 1, len(frontier))
        log.info("lists: %d new Indian lists at depth %d", len(found), depth)
        frontier = sorted(found)
    for title in frontier:                      # links of the deepest lists
        fetch_links(title, links_dir)

    fetch_pages(set(depths), raw_dir, "pages")
    (raw_dir / "lists.json").write_text(json.dumps(depths, indent=1, ensure_ascii=False), encoding="utf-8")
    return depths


# --------------------------------------------------------------------------
# Resolve
# --------------------------------------------------------------------------

def _fetch_grouped(qids: list[str], attributes: list[str], base: str, cache_dir: Path,
                   batch_size: int) -> dict[str, list[dict]]:
    """``seed.fetch_for_items`` that stays correct when a later run asks for more items."""
    results: dict[str, list[dict]] = {attribute: [] for attribute in attributes}
    for number, group in enumerate(ledger.groups(cache_dir / f"{base}_ledger.json", qids)):
        fetched = seed.fetch_for_items(group, attributes, ledger.prefix(base, number), cache_dir, batch_size)
        for attribute in attributes:
            results[attribute] += fetched[attribute]
    return results


def resolve(run_id: str) -> dict:
    raw_dir = config.RAW_WIKIPEDIA_LISTS_DIR / run_id
    cache_dir = config.RAW_WIKIDATA_DIR / run_id
    out_dir = config.SEED_DIR / run_id
    depths: dict[str, int] = json.loads((raw_dir / "lists.json").read_text(encoding="utf-8"))

    films = pd.read_parquet(out_dir / "films_seed.parquet")
    seed_qids = set(films["qid"])
    film_classes = {row["v"] for row in run_query("film_classes", "", cache_dir)}   # cached by the seed step
    known_types = seed.collect(run_query("indian_types", "", cache_dir))

    # 1. Pages the lists link to, and what kind of thing each one is.
    list_links = {title: linked_pages(fetch_links(title, raw_dir / "links")) for title in depths}
    linked_qids = {page["qid"] for pages, _ in list_links.values() for page in pages.values() if page["qid"]}
    unknown = sorted(linked_qids - seed_qids - set(known_types), key=lambda q: int(q[1:]))
    log.info("lists: %d linked items, %d need a type lookup", len(linked_qids), len(unknown))
    types = seed.collect(_fetch_grouped(unknown, ["types"], "list", cache_dir, TYPE_BATCH_SIZE)["types"])

    # Wikidata types a few "List of ..." pages as films; a list page is never a film.
    list_page_qids = {page["qid"] for pages, _ in list_links.values() for title, page in pages.items()
                      if page["qid"] and seed.NOT_A_FILM_PAGE.search(title)}

    def is_film(qid: str | None) -> bool:
        if not qid or qid in list_page_qids:
            return False
        return qid in seed_qids or bool(types.get(qid, known_types.get(qid, set())) & film_classes)

    # 2. Entries written on each list page.
    wikitext = {page["title"]: page["wikitext"] for batch_file in sorted(raw_dir.glob("pages_*.json.gz"))
                for page in wikipedia.iter_pages(batch_file) if page["wikitext"]}
    parsed: dict[str, tuple[list[tuple[Entry, str | None, dict | None]], int]] = {}
    for title in depths:
        pages, aliases = list_links[title]
        entries, unparsed = extract_entries(wikitext.get(title, ""))
        kept, seen = [], set()
        for entry in entries:
            if (entry.label, entry.target) in seen:
                continue
            if entry.found_by == "item_text" and NOT_A_LIST_OF_FILMS.search(title):
                unparsed += 1
                continue
            seen.add((entry.label, entry.target))
            page_title = aliases.get(entry.target, entry.target) if entry.target else None
            kept.append((entry, page_title, pages.get(page_title) if page_title else None))
        parsed[title] = (kept, unparsed)

    # 3. Entries that do not link to a film: look for the film's article under its likely names.
    def entry_years(title: str, entry: Entry) -> tuple[int, int] | None:
        return (entry.year, entry.year) if entry.year else list_year_range(title)

    def entry_candidates(title: str, entry: Entry) -> list[tuple[str, str]]:
        language, _ = list_language_and_year(title)
        years = entry_years(title, entry)
        exact_year = years[0] if years and years[0] == years[1] else None
        return candidate_titles(entry.label, language, exact_year)

    needs_match = [(title, entry) for title, (kept, _) in parsed.items() for entry, _, page in kept
                   if not (page and is_film(page["qid"]))]
    lookups = lookup_titles({candidate for title, entry in needs_match
                             for candidate, _ in entry_candidates(title, entry)}, raw_dir / "title_lookups")
    found_qids = {hit["qid"] for hit in lookups.values() if hit["qid"] and not hit["missing"]}
    newly_unknown = sorted(found_qids - seed_qids - set(known_types) - set(unknown), key=lambda q: int(q[1:]))
    log.info("lists: %d entries need a title match, %d found items need a type lookup",
             len(needs_match), len(newly_unknown))
    types.update(seed.collect(
        _fetch_grouped(unknown + newly_unknown, ["types"], "list", cache_dir, TYPE_BATCH_SIZE)["types"]))

    # 4. Details of every film met here that the seed does not hold.
    candidate_films = sorted((q for q in unknown + newly_unknown if is_film(q)), key=lambda q: int(q[1:]))
    attributes = [*seed.DETAIL_ATTRIBUTES, "enwiki"]
    details = _fetch_grouped(candidate_films, attributes, "listfilm", cache_dir, seed.VALUES_BATCH_SIZE)
    countries = seed.collect(details["country"])
    candidate_table = seed.build_item_table(set(candidate_films), details)
    known_films = pd.concat([films, candidate_table]).drop_duplicates("qid").set_index("qid")

    # 5. Decide each title match, using what Wikidata and the article itself say about the film.
    def film_hit(candidate: str) -> dict | None:
        hit = lookups.get(candidate)
        found = hit and not hit["missing"] and is_film(hit["qid"]) and hit["qid"] in known_films.index
        return hit if found else None

    article_dir = raw_dir / "candidate_articles"
    fetch_pages({hit["page"] for title, entry in needs_match for candidate, _ in entry_candidates(title, entry)
                 if (hit := film_hit(candidate))}, article_dir, "article")
    evidence = {page["title"]: article_evidence(page["wikitext"])
                for batch_file in sorted(article_dir.glob("article_*.json.gz"))
                for page in wikipedia.iter_pages(batch_file) if page["wikitext"]}

    matched: dict[tuple[str, Entry], tuple[str, str]] = {}      # accepted: (page title, qid)
    possible: dict[tuple[str, Entry], str] = {}                 # a same-named film article, not accepted
    for title, entry in needs_match:
        language, _ = list_language_and_year(title)
        years = entry_years(title, entry)
        for candidate, form in entry_candidates(title, entry):
            hit = film_hit(candidate)
            if not hit:
                continue
            qid = hit["qid"]
            article_years, article_languages = evidence.get(hit["page"], (set(), set()))
            film_year = known_films.at[qid, "year"]
            film_years = article_years if pd.isna(film_year) else article_years | {int(film_year)}
            film_languages = set(known_films.at[qid, "languages"]) | article_languages
            indian = qid in seed_qids or is_indian_list_film(countries.get(qid, set()))
            if indian and accept_title_match(form, film_years, film_languages, years, language):
                matched[(title, entry)] = (hit["page"], qid)
                break
            possible.setdefault((title, entry), hit["page"])
        else:
            continue
        possible.pop((title, entry), None)

    linked_new = {q for q in unknown if is_film(q) and is_indian_list_film(countries.get(q, set()))}
    matched_new = {qid for _, qid in matched.values()} - seed_qids - linked_new
    added_qids = linked_new | matched_new
    added = candidate_table[candidate_table["qid"].isin(added_qids)].copy()
    added["source"] = ["wikipedia_list" if qid in linked_new else "wikipedia_list_title_match" for qid in added["qid"]]
    # Wikidata rarely has a language or year for these films; the lists that name them do.
    listed_on: dict[str, set[str]] = {}
    for title, (pages, _) in list_links.items():
        for qid in {page["qid"] for page in pages.values()} & added_qids:
            listed_on.setdefault(qid, set()).add(title)
    for (title, _), (_, qid) in matched.items():
        if qid in added_qids:
            listed_on.setdefault(qid, set()).add(title)
    added["listed_on"] = [sorted(listed_on.get(qid, [])) for qid in added["qid"]]
    all_film_qids = seed_qids | added_qids
    foreign_qids = {q for q in unknown if is_film(q)} - added_qids      # kept as light records, not as Indian films

    # 6. Per-list tables and the verification file.
    film_info = known_films
    list_rows, list_only, checklist = [], [], []
    foreign_rows: dict[str, set[str]] = {}       # foreign film -> lists that give it a row
    # Which films' articles are saved (by ``sutradhar-ingest wikipedia``; run resolve again after it).
    downloaded = wikipedia.downloaded_qids(config.RAW_WIKIPEDIA_DIR / run_id)

    def check(list_title: str, language, year, entry_year, label: str, status: str, found_by: str,
              linked_title: str | None = None, qid: str | None = None, possible_title: str | None = None) -> None:
        """One line of the human verification file."""
        known = qid in all_film_qids
        described = known or qid in foreign_qids
        checklist.append({
            "list_title": list_title, "list_url": wikipedia_url(list_title),
            "list_language": language, "list_year": year, "entry_year": entry_year,
            "title_on_list": label, "status": status,
            "wikidata_id": qid, "dataset_title": film_info.at[qid, "title_en"] if described else None,
            "dataset_year": film_info.at[qid, "year"] if described else None,
            "imdb_id": film_info.at[qid, "imdb_id"] if described else None,
            "article": linked_title,
            "article_url": wikipedia_url(linked_title) if linked_title and status != "title_only_red_link" else None,
            "article_downloaded": ("yes" if qid in downloaded else "no") if known else None,
            "possible_article_url": wikipedia_url(possible_title) if possible_title else None,
            "found_by": found_by,
        })

    def held(qid: str) -> str:
        return "in_dataset_added_from_list" if qid in added_qids else "in_dataset"

    for title, depth in sorted(depths.items()):
        pages, _ = list_links[title]
        language, year = list_language_and_year(title)
        page_qids = {page["qid"] for page in pages.values() if page["qid"]}
        kept, unparsed = parsed[title]
        without_article = matched_here = foreign_here = 0
        entry_qids: set[str] = set()
        for entry, page_title, page in kept:
            common = (title, language, year, entry.year, entry.label)
            if page and page["qid"] in all_film_qids:        # a film we hold, linked from the list
                check(*common, held(page["qid"]), entry.found_by, page_title, page["qid"])
                entry_qids.add(page["qid"])
                continue
            if page and is_film(page["qid"]):
                check(*common, "foreign_film_light_record", entry.found_by, page_title, page["qid"])
                foreign_rows.setdefault(page["qid"], set()).add(title)
                foreign_here += 1
                continue                                    # a foreign film: a light record, not an Indian film
            if (title, entry) in matched:                   # its article was found by name
                match_title, qid = matched[(title, entry)]
                check(*common, held(qid) + "_matched_by_title", entry.found_by, match_title, qid)
                entry_qids.add(qid)
                matched_here += 1
                continue
            if entry.target is None:
                kind = "unlinked"
            elif page is None or page["missing"]:
                kind = "red_link"
            elif entry.found_by == "item_link":
                continue                                    # a plain link to a person or topic
            else:
                kind = "links_to_other_page"                # e.g. redirects to the director
            without_article += 1
            possible_title = possible.get((title, entry))
            list_only.append({"list_title": title, "language": language, "year": year, "entry_year": entry.year,
                              "title": entry.label, "kind": kind, "found_by": entry.found_by,
                              "possible_article": possible_title})
            check(*common, f"title_only_{kind}", entry.found_by, page_title, page["qid"] if page else None,
                  possible_title)
        # Films the page links to outside a recognised row (prose, notes, rows not understood).
        for page_title, page in sorted(pages.items()):
            if page["qid"] in all_film_qids and page["qid"] not in entry_qids:
                check(title, language, year, None, page_title, held(page["qid"]), "page_link", page_title, page["qid"])
        list_rows.append({
            "list_title": title, "depth": depth, "language": language, "year": year,
            "exists_on_wikipedia": title in wikitext, "entries_found": len(kept),
            "rows_not_understood": unparsed,
            "films_linked": len(page_qids & all_film_qids), "films_in_seed": len(page_qids & seed_qids),
            "films_added": len(page_qids & added_qids), "films_matched_by_title": matched_here,
            "rows_without_article": without_article, "foreign_film_rows": foreign_here,
            "mixes_countries": is_mixed_list(foreign_here, len(entry_qids)),
        })

    lists_table = pd.DataFrame.from_records(list_rows)
    list_only_table = pd.DataFrame.from_records(list_only, columns=[
        "list_title", "language", "year", "entry_year", "title", "kind", "found_by", "possible_article"])
    for table in (list_only_table, lists_table):
        table["year"] = table["year"].astype("Int64")
    list_only_table["entry_year"] = list_only_table["entry_year"].astype("Int64")
    mixed_lists = set(lists_table.loc[lists_table["mixes_countries"], "list_title"])
    list_only_table["list_mixes_countries"] = list_only_table["list_title"].isin(mixed_lists)

    # Foreign films the lists link to: light records, as for foreign originals in the seed.
    foreign = candidate_table[candidate_table["qid"].isin(foreign_qids)].copy()
    mentioned_on: dict[str, set[str]] = {}
    for title, (pages, _) in list_links.items():
        for qid in {page["qid"] for page in pages.values()} & foreign_qids:
            mentioned_on.setdefault(qid, set()).add(title)
    foreign["mentioned_on"] = [sorted(mentioned_on.get(qid, [])) for qid in foreign["qid"]]
    foreign["listed_as_entry_on"] = [sorted(foreign_rows.get(qid, [])) for qid in foreign["qid"]]
    foreign.to_parquet(out_dir / "foreign_films_from_lists.parquet", index=False)
    added.to_parquet(out_dir / "films_added_from_lists.parquet", index=False)
    lists_table.to_parquet(out_dir / "list_pages.parquet", index=False)
    list_only_table.to_parquet(out_dir / "list_only_entries.parquet", index=False)

    # Files for a person to check against Wikipedia; utf-8-sig so spreadsheets read them correctly.
    checklist_table = pd.DataFrame.from_records(checklist)
    checklist_table.insert(7, "list_mixes_countries",
                           checklist_table["list_title"].isin(mixed_lists).map({True: "yes", False: ""}))
    for column in ("list_year", "entry_year", "dataset_year"):
        checklist_table[column] = checklist_table[column].astype("Int64")
    checklist_table.to_csv(out_dir / "list_verification.csv", index=False, encoding="utf-8-sig")
    status_counts = (checklist_table.groupby(["list_title", "status"]).size().unstack(fill_value=0)
                     .reset_index())
    summary = lists_table.merge(status_counts, on="list_title", how="left").fillna(0)
    summary.insert(1, "list_url", summary["list_title"].map(wikipedia_url))
    count_columns = [column for column in status_counts.columns if column != "list_title"]
    summary[count_columns] = summary[count_columns].astype(int)
    summary.to_csv(out_dir / "list_verification_summary.csv", index=False, encoding="utf-8-sig")

    listed_films = ({page["qid"] for pages, _ in list_links.values() for page in pages.values()}
                    | {qid for _, qid in matched.values()}) & all_film_qids
    report = {
        "run_id": run_id,
        "list_pages": len(depths),
        "list_pages_by_depth": dict(sorted(Counter(depths.values()).items())),
        "list_pages_linked_but_not_written_yet": int((~lists_table["exists_on_wikipedia"]).sum()),
        "distinct_items_linked": len(linked_qids),
        "films_on_lists_in_dataset": len(listed_films),
        "of_which_already_in_seed": len(listed_films & seed_qids),
        "films_added_to_dataset": len(added_qids),
        "added_because_a_list_links_to_them": len(linked_new),
        "added_because_their_article_was_found_by_title": len(matched_new),
        "added_with_enwiki_article": int(added["enwiki_title"].notna().sum()),
        "foreign_films_kept_as_light_records": len(foreign_qids),
        "of_which_have_a_row_on_a_list": len(foreign_rows),
        "lists_that_mix_countries": sorted(mixed_lists),
        "rows_without_article_on_mixed_lists": int(list_only_table["list_mixes_countries"].sum()),
        "seed_films_not_on_any_list": len(seed_qids - listed_films),
        "entries_matched_to_an_article_by_title": len(matched),
        "rows_without_article": dict(Counter(list_only_table["kind"])),
        "rows_without_article_with_a_possible_article": int(list_only_table["possible_article"].notna().sum()),
        "rows_without_article_found_by": dict(Counter(list_only_table["found_by"])),
        "distinct_titles_without_article": int(
            list_only_table.assign(key=list_only_table["title"].str.casefold())
            .drop_duplicates(["key", "language"]).shape[0]),
        "rows_not_understood": int(lists_table["rows_not_understood"].sum()),
        "verification_file_rows_by_status": dict(Counter(checklist_table["status"])),
        "dataset_films_on_lists_with_article_downloaded": len(listed_films & downloaded),
        "dataset_films_on_lists_without_article_downloaded": len(listed_films - downloaded),
    }
    (out_dir / "list_reconciliation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile the seed with Wikipedia's lists of Indian films.")
    parser.add_argument("step", choices=["crawl", "resolve", "all"])
    parser.add_argument("--run", default=dt.date.today().isoformat())
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run):
        parser.error("--run may contain only letters, digits, '-' and '_'")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.step in ("crawl", "all"):
        depths = crawl(args.run)
        print(json.dumps({"list_pages": len(depths), "by_depth": dict(Counter(depths.values()))}, indent=2))
    if args.step in ("resolve", "all"):
        print(json.dumps(resolve(args.run), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
