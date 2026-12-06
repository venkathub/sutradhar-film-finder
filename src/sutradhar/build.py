"""Phase 3: assemble the final clean tables.

``imdb``    keeps the rows of IMDb's files that belong to dataset films.
``tables``  merges Wikidata, Wikipedia and IMDb into ``data/clean/<run>/``:

- ``movie.parquet``            one row per film
- ``plot.parquet``             plot and lead text, with the article revision
- ``person.parquet``           everyone credited who could be identified
- ``cast_credit.parquet``      one row per actor per film
- ``crew_credit.parquet``      one row per person per role per film
- ``company_credit.parquet``   studios and distributors
- ``derivation_link.parquet``  "film X comes from work Y"
- ``foreign_film.parquet``     light records for films outside the dataset

A person is identified by a Wikidata id, else by an IMDb name id. A name with
neither stays a name on its credit row: two films' "Ali" are never assumed to
be one person. The only name matching done is inside a single film, where the
same name from two sources is taken to be the same credit.

IMDb-derived files are for personal use only and are never redistributed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import logging
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

from . import audit, config, seed
from .wikidata import read_cached

log = logging.getLogger(__name__)

IMDB_CHUNK_ROWS = 2_000_000
IMDB_NAME_ID = re.compile(r"^nm\d+$")
SOURCES = ["wikipedia", "wikidata", "imdb"]               # also the order of trust for a character name
WIKIDATA_ROLES = {"director": "director", "producer": "producer", "screenwriter": "writer",
                  "composer": "composer", "cinematographer": "cinematographer", "editor": "editor"}
WIKIPEDIA_ROLES = {"director": "director", "producer": "producer", "writer": "writer", "screenplay": "writer",
                   "story": "writer", "dialogue": "writer", "composer": "composer",
                   "cinematographer": "cinematographer", "editor": "editor", "narrator": "narrator"}
WRITING_DETAILS = {"screenplay", "story", "dialogue"}
COMPANY_ROLES = {"studio", "distributor"}
IMDB_CAST = {"actor", "actress"}
IMDB_CREW = {"director", "producer", "writer", "composer", "cinematographer", "editor"}
RELATION_RANK = {"remake": 0, "dub": 1, "adaptation": 2, "based_on": 3}
MAX_RUNTIME_MINUTES = 900
SIMILAR_NAME_RATIO = 0.88           # share of matching letters for two spellings to count as one name
MIN_SIMILAR_NAME_LENGTH = 6
COMPATIBLE_NAME_RATIO = 0.8         # for names the context has already narrowed to one candidate
# Roles a film usually gives to one person; producers and writers often share a family name.
SINGLE_HOLDER_ROLES = {"director", "cinematographer", "editor", "composer"}
MIN_CHARACTER_LENGTH = 4            # a character name shorter than this is not evidence of who plays it
DUPLICATE_ITEM_SHARE = 0.25         # share of the rarer item's films in which two items must meet to be one person
LEARNED_ID_SHARE = 0.8              # share of an IMDb id's matched films that must agree on one person
CREDIT_COLUMNS = ["movie_qid", "role", "role_detail", "qid", "nm", "name", "character_name", "billing_order",
                  "source"]


# --------------------------------------------------------------------------
# Pure helpers (unit tested)
# --------------------------------------------------------------------------

def name_key(name: str | None) -> str:
    """A name reduced to letters and digits, for matching spellings of one name inside a film."""
    if not isinstance(name, str):
        return ""
    text = unicodedata.normalize("NFKD", name)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def adopt_ids(rows: pd.DataFrame, column: str) -> pd.DataFrame:
    """Give rows that lack ``column`` the id carried by the same name in the same film.

    The same role is tried first: a film can credit an actor and a director
    of one name, and each should take the id of their own namesake. Nothing is
    adopted when the name stands under two different ids.
    """
    for scope in (["movie_qid", "role", "name_key"], ["movie_qid", "name_key"]):
        known = rows[rows[column].notna() & (rows["name_key"] != "")]
        known = known[[*scope, column]].drop_duplicates()
        known = known[~known.duplicated(scope, keep=False)]
        merged = rows.merge(known.rename(columns={column: "_adopted"}), on=scope, how="left")
        merged[column] = merged[column].fillna(merged["_adopted"])
        rows = merged.drop(columns="_adopted")
    return rows


def same_person_in_film(name: str, other: str) -> bool:
    """Whether two differently spelled names in one film's credits are one person.

    True for the same words in another order ("Manon M" / "M. Manon") and for
    spellings that differ by a letter or two ("Aadithya" / "Adithya"). A short
    name inside a longer one ("Surya" / "Surya Prakash") is not enough.
    """
    words, other_words = sorted(_words(name)), sorted(_words(other))
    if words and words == other_words:
        return True
    key, other_key = name_key(name), name_key(other)
    if min(len(key), len(other_key)) < MIN_SIMILAR_NAME_LENGTH:
        return False
    return difflib.SequenceMatcher(None, key, other_key).ratio() >= SIMILAR_NAME_RATIO


def _words(name: str) -> list[str]:
    return [name_key(word) for word in re.split(r"[\s.]+", name) if name_key(word)]


def pair_similar_names(names: list[str], others: list[str]) -> dict[str, str]:
    """Pair names across two lists; a name that resembles two candidates is left unpaired."""
    matches = {name: [other for other in others if same_person_in_film(name, other)] for name in names}
    claimed = Counter(found[0] for found in matches.values() if len(found) == 1)
    return {name: found[0] for name, found in matches.items() if len(found) == 1 and claimed[found[0]] == 1}


def compatible_names(name: str, other: str) -> bool:
    """A looser test than ``same_person_in_film``, for use where the context leaves one candidate.

    True when one name's words are all in the other ("Sivam" / "Sivam M",
    "Ramkumar" / "Ramkumar Subbaraman"), initials aside, or the names without
    initials are spelled alike ("Raghavan" / "N. Ragavan").
    """
    words = [word for word in _words(name) if len(word) > 1]
    other_words = [word for word in _words(other) if len(word) > 1]
    if not words or not other_words:
        return False
    short, long = sorted((set(words), set(other_words)), key=len)
    if short <= long and max(map(len, short)) >= 4:
        # "Rahul H. A." is not "Rahul Deva": an initial on the shorter name must fit a word the longer one adds.
        shorter = name if set(words) == short else other
        initials = {word for word in _words(shorter) if len(word) == 1}
        added = {word[0] for word in long - short}
        if not initials or not added or initials & added:
            return True
    return difflib.SequenceMatcher(None, "".join(words), "".join(other_words)).ratio() >= COMPATIBLE_NAME_RATIO


def share_a_long_word(name: str, other: str) -> bool:
    """Whether two names have a word of five letters or more in common ("Aneel Kanneganti" / "Ani Kanneganti")."""
    words, other_words = set(_words(name)), set(_words(other))
    if not any(len(word) >= 5 for word in words & other_words):
        return False
    # The rest must at least start alike: "Manoj Shaw" and "Manoj Gupta" share a first name, nothing more.
    rest, other_rest = {word[0] for word in words - other_words}, {word[0] for word in other_words - words}
    return not rest or not other_rest or bool(rest & other_rest)


def pair_in_context(loose: dict[str, tuple[set[str], str]], open_: dict[str, tuple[set[str], str]]) -> dict[str, str]:
    """Pair one film's unmatched IMDb names (``loose``) with its unmatched names from the other sources.

    Each side maps a name to (its roles, its character as a ``name_key``). Three
    kinds of evidence, strongest first: a similar spelling; the same character
    played, by names that are compatible; the only name left on each side of
    one crew role, compatible or sharing a long word.
    """
    pairs = {name: other for name, other in pair_similar_names(list(loose), list(open_)).items()
             if name_key(name) != name_key(other)}      # the same name: exact matching already declined this pair

    def unpaired(side: dict, taken) -> dict:
        return {name: value for name, value in side.items() if name not in taken}

    def by_character(side: dict) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for name, (roles, character) in side.items():
            if "cast" in roles and len(character) >= MIN_CHARACTER_LENGTH:
                found.setdefault(character, []).append(name)
        return found

    left, right = by_character(unpaired(loose, pairs)), by_character(unpaired(open_, pairs.values()))
    for character in left.keys() & right.keys():
        if len(left[character]) == 1 and len(right[character]) == 1 \
                and compatible_names(left[character][0], right[character][0]):
            pairs[left[character][0]] = right[character][0]

    crew_roles = {role for roles, _ in loose.values() for role in roles} - {"cast"}
    for role in sorted(crew_roles):
        left_names = [name for name, (roles, _) in unpaired(loose, pairs).items() if role in roles]
        right_names = [name for name, (roles, _) in unpaired(open_, pairs.values()).items() if role in roles]
        if len(left_names) == 1 and len(right_names) == 1 and (
                compatible_names(left_names[0], right_names[0])
                or (role in SINGLE_HOLDER_ROLES and share_a_long_word(left_names[0], right_names[0]))):
            pairs[left_names[0]] = right_names[0]
    return pairs


def _by_film(rows: pd.DataFrame) -> dict[str, dict[str, tuple[set[str], str]]]:
    """{film: {name: (roles, character key)}} for ``pair_in_context``."""
    films: dict[str, dict[str, tuple[set[str], str]]] = {}
    for film, name, role, character in zip(rows["movie_qid"], rows["name"], rows["role"], rows["character_name"]):
        roles, known = films.setdefault(film, {}).setdefault(name, (set(), ""))
        roles.add(role)
        films[film][name] = (roles, known or name_key(character))
    return films


def adopt_similar_names(rows: pd.DataFrame) -> pd.DataFrame:
    """Join credits that exact matching left apart: IMDb's on one side, everyone else's on the other.

    One side is every credit IMDb gives and Wikipedia does not; the other is
    every credit IMDb does not give. ``pair_in_context`` decides which of them
    are one person. A name that stands for two credits on its side is left
    out, since which one is meant cannot be told. Joined rows are marked
    ``similar_name`` so they can be reviewed or dropped.
    """
    rows = rows.copy()
    rows["similar_name"] = False
    key = rows["qid"].fillna("imdb:" + rows["nm"]).fillna("name:" + rows["name_key"])
    credit = [rows["movie_qid"], key]
    in_imdb = (rows["source"] == "imdb").groupby(credit).transform("any")
    in_wikipedia = (rows["source"] == "wikipedia").groupby(credit).transform("any")
    named = rows["name"].notna() & (rows["name_key"] != "")

    def side(mask: pd.Series) -> tuple[dict, dict]:
        part = rows[mask & named].assign(_key=key[mask & named])
        credits_per_name = part.groupby(["movie_qid", "name_key"])["_key"].transform("nunique")
        part = part[credits_per_name.to_numpy() == 1]
        return _by_film(part), dict(zip(zip(part["movie_qid"], part["name"]), part["_key"]))

    imdb_side, imdb_key = side(in_imdb & ~in_wikipedia)
    other_side, other_key = side(~in_imdb)
    films_of = rows.dropna(subset=["qid"]).groupby("qid")["movie_qid"].nunique().to_dict()
    ids = rows.assign(_key=key).drop_duplicates(["movie_qid", "_key"]).set_index(["movie_qid", "_key"])[["qid", "nm"]]
    ids = {index: (qid if isinstance(qid, str) else None, nm if isinstance(nm, str) else None)
           for index, qid, nm in zip(ids.index, ids["qid"], ids["nm"])}

    new_qid, new_nm, drop_nm = {}, {}, set()
    for film, names in imdb_side.items():
        if film not in other_side:
            continue
        pairs = {(imdb_key[(film, name)], other_key[(film, other)])
                 for name, other in pair_in_context(names, other_side[film]).items()}
        once = Counter(left for left, _ in pairs) + Counter(right for _, right in pairs)
        for left, right in pairs:
            if once[left] != 1 or once[right] != 1:
                continue                                   # two spellings of one credit paired with two credits
            (left_qid, left_nm), (right_qid, _) = ids[(film, left)], ids[(film, right)]
            qid = max(filter(None, (right_qid, left_qid)), key=lambda q: films_of.get(q, 0), default=None)
            if qid:
                new_qid[(film, left)] = new_qid[(film, right)] = qid
                if not left_qid:
                    drop_nm.add((film, left))              # a look-alike is not proof that this IMDb id is that person's
            else:
                new_nm[(film, right)] = left_nm

    film_key = pd.Series(list(zip(rows["movie_qid"], key)), index=rows.index)
    joined = film_key.isin(new_qid.keys() | new_nm.keys() | {(film, "imdb:" + nm) for (film, _), nm in new_nm.items()})
    rows["qid"] = film_key.map(new_qid).astype("object").fillna(rows["qid"])
    rows["nm"] = film_key.map(new_nm).astype("object").fillna(rows["nm"])
    rows.loc[film_key.isin(drop_nm), "nm"] = None
    rows["similar_name"] = joined
    return rows


def duplicate_items(rows: pd.DataFrame) -> pd.DataFrame:
    """Pairs of Wikidata people that one film credits under the same name from different sources.

    Wikidata often holds two items for one person: the one a Wikipedia article
    links to, and one created from IMDb. A film whose article links the first
    while Wikidata or IMDb names the second shows both. A source that itself
    lists the name under two items means two people, and gives no pair.
    Returns one row per (film, item, other item).
    """
    known = rows[rows["qid"].notna() & (rows["name_key"] != "")].drop_duplicates(["movie_qid", "name_key", "qid", "source"])
    several = known.groupby(["movie_qid", "name_key"])["qid"].transform("nunique") == 2
    known = known[several.to_numpy()]
    per_source = known.groupby(["movie_qid", "name_key", "source"])["qid"].transform("nunique")
    two_people = known.assign(_many=per_source.to_numpy() > 1).groupby(["movie_qid", "name_key"])["_many"].transform("any")
    known = known[~two_people.to_numpy()]
    pairs = known.groupby(["movie_qid", "name_key"])["qid"].agg(lambda qids: tuple(sorted(set(qids)))).reset_index()
    return pd.DataFrame({"movie_qid": pairs["movie_qid"], "first_qid": pairs["qid"].str[0],
                         "second_qid": pairs["qid"].str[1]})


def merge_duplicate_items(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give one id to a person a film credits under two Wikidata items; return (rows, alias table).

    Where the two items meet in a fair share of the rarer one's films they are
    one person everywhere: the rarer id becomes an alias of the other. Where
    they meet only now and then (a link to a namesake's page), the film alone
    is corrected, in favour of the item more of that film's sources give.
    """
    pairs = duplicate_items(rows)
    films_of = rows.dropna(subset=["qid"]).groupby("qid")["movie_qid"].nunique()
    together = pairs.groupby(["first_qid", "second_qid"]).size().reset_index(name="films_together")
    alias: dict[str, str] = {}
    records = []
    for first, second, count in together.itertuples(index=False):
        rarer, kept = sorted((first, second), key=lambda qid: (films_of[qid], -int(qid[1:])))
        if count >= DUPLICATE_ITEM_SHARE * films_of[rarer] and rarer not in alias and kept not in alias:
            alias[rarer] = kept
            records.append({"alias_id": rarer, "person_id": kept, "films_together": count,
                            "alias_films": int(films_of[rarer])})
    for rarer, kept in list(alias.items()):               # an alias of an alias
        alias[rarer] = alias.get(kept, kept)
    rows = rows.copy()
    sources_in_film = rows.dropna(subset=["qid"]).groupby(["movie_qid", "qid"])["source"].agg(set).to_dict()

    def weight(film: str, qid: str) -> tuple:
        # More sources first; a page link alone is the weakest evidence, since namesakes share page names.
        sources = sources_in_film[(film, qid)]
        return len(sources), sources != {"wikipedia"}, films_of[qid]

    in_film = {}
    for film, first, second in pairs.itertuples(index=False):
        if first in alias or second in alias:
            continue
        dropped, kept = sorted((first, second), key=lambda qid: weight(film, qid))
        in_film[(film, dropped)] = kept
    local = pd.Series(list(zip(rows["movie_qid"], rows["qid"])), index=rows.index).map(in_film).astype("object")
    rows["qid"] = local.fillna(rows["qid"].map(alias).astype("object")).fillna(rows["qid"])
    return rows, pd.DataFrame(records, columns=["alias_id", "person_id", "films_together", "alias_films"])


def learn_imdb_ids(rows: pd.DataFrame, labels: dict[str, str]) -> dict[str, str]:
    """IMDb name ids that films show to be a Wikidata person, where Wikidata does not say so.

    Inside a film an IMDb credit takes the id of a same-named credit. When
    that happens in two films or more, nearly always with the same person, and
    the person's Wikidata name fits the IMDb name, the id is theirs everywhere.
    """
    seen = rows[(rows["source"] == "imdb") & rows["qid"].notna() & rows["nm"].notna()]
    counts = seen.groupby(["nm", "qid"])["movie_qid"].nunique().reset_index(name="films")
    total = counts.groupby("nm")["films"].transform("sum")
    best = counts[(counts["films"] >= 2) & (counts["films"] >= LEARNED_ID_SHARE * total)]
    names = seen.drop_duplicates("nm").set_index("nm")["name"]
    return {nm: qid for nm, qid in zip(best["nm"], best["qid"])
            if qid in labels and nm in names.index and same_person_in_film(str(names[nm]), labels[qid])}


def identify(rows: pd.DataFrame, nm_to_qid: dict[str, str], qid_to_nm: dict[str, str],
             labels: dict[str, str] | None = None) -> pd.DataFrame:
    """Add ``person_id`` and ``credit_key`` to raw credit rows from all sources.

    ``labels`` are the Wikidata names of people, used to check an IMDb id
    learned from films. The alias table is returned in ``attrs["aliases"]``.
    """
    rows = rows.copy()
    rows["name_key"] = rows["name"].map(name_key)
    rows[["qid", "nm"]] = rows[["qid", "nm"]].astype("object")
    rows["qid"] = rows["qid"].fillna(rows["nm"].map(nm_to_qid))
    rows, aliases = merge_duplicate_items(rows)
    rows = adopt_ids(rows, "qid")
    learned = learn_imdb_ids(rows[rows["nm"].notna() & ~rows["nm"].isin(nm_to_qid)], labels or {})
    rows["qid"] = rows["qid"].fillna(rows["nm"].map(learned))
    rows["nm"] = rows["nm"].fillna(rows["qid"].map(qid_to_nm))
    rows = adopt_ids(rows, "nm")
    rows = adopt_similar_names(rows)
    rows["person_id"] = rows["qid"].fillna("imdb:" + rows["nm"])
    fallback = rows["name_key"].where(rows["name_key"] != "", rows["name"].fillna(""))
    rows["credit_key"] = rows["person_id"].fillna("name:" + fallback)
    rows.attrs["aliases"] = aliases
    rows.attrs["learned_imdb_ids"] = len(learned)
    return rows


def merge_credits(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """One row per ``by`` group: first non-empty value per column in order of trust, plus the sources."""
    rows = rows.assign(_rank=rows["source"].map(SOURCES.index)).sort_values([*by, "_rank", "billing_order"])
    for source in SOURCES:
        rows[f"_in_{source}"] = rows["source"] == source
    grouped = rows.groupby(by, sort=False)
    merged = grouped[["person_id", "name", "character_name", "billing_order"]].first()
    flags = grouped[[f"_in_{source}" for source in SOURCES]].max()
    merged["similar_name"] = grouped["similar_name"].max()
    merged["sources"] = ""
    for source in SOURCES:
        merged["sources"] += flags[f"_in_{source}"].map({True: source + ",", False: ""})
    merged["sources"] = merged["sources"].str.rstrip(",")
    return merged.reset_index()


def choose_source(candidates: list[dict], relation: str) -> dict | None:
    """Pick the work a film derives from out of the links that follow the statement.

    ``candidates`` are in reading order, each with ``is_film``, ``is_work`` and
    ``is_human``. A remake or dub comes from a film; an adaptation comes from
    any creative work. Authors, languages and places are never the source.
    """
    wanted = "is_film" if relation in ("remake", "dub") else "is_work"
    for candidate in candidates:
        if candidate[wanted] and not candidate["is_human"]:
            return candidate
    return None


def is_latin(text: str) -> bool:
    """Whether every letter of ``text`` is in the Latin script."""
    letters = [ch for ch in text if ch.isalpha()]
    return bool(letters) and all("LATIN" in unicodedata.name(ch, "") for ch in letters)


def pick_label(labels: list[tuple[str, str]]) -> tuple[str, str] | None:
    """One (label, language code) for an item that has no English label.

    A label in Latin letters is preferred, since it reads as a title in an
    English answer; otherwise the first label by language code.
    """
    ordered = sorted(labels, key=lambda pair: (not is_latin(pair[1]), pair[0]))
    if not ordered:
        return None
    language, label = ordered[0]
    return re.sub(r"\s*\([^()]*\)$", "", label) or label, language      # "पिकनिक (1989 फ़िल्म)": the bracket is not the title


def first_filled(*columns: tuple[str, pd.Series]) -> tuple[pd.Series, pd.Series]:
    """First non-null value across named columns, and the name of the column it came from."""
    value = pd.Series(pd.NA, index=columns[0][1].index, dtype="object")
    origin = pd.Series(pd.NA, index=value.index, dtype="object")
    for name, column in columns:
        take = value.isna() & column.notna()
        value = value.where(~take, column)
        origin = origin.where(~take, name)
    return value, origin


def _filled_list(values) -> list | None:
    """A list cell, or None when it is empty or missing."""
    return list(values) if values is not None and not isinstance(values, float) and len(values) else None


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_films(run_id: str) -> pd.DataFrame:
    return seed.dataset_films(run_id)


def wikidata_statements(cache_dir: Path, kind: str) -> pd.DataFrame:
    """Rows of one credit kind from every cached Wikidata result (seed scope and added films)."""
    frames = [pd.DataFrame(read_cached(file)) for file in sorted(cache_dir.glob(f"*credit_{kind}.json"))]
    frames = [frame for frame in frames if not frame.empty]
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return table.reindex(columns=["f", "v", "vLabel", "vLang", "vImdb", "role", "roleLabel", "roleName"])


def _read_imdb(path: Path, columns: list[str], key: str, wanted: set[str]) -> pd.DataFrame:
    kept = []
    reader = pd.read_csv(path, sep="\t", dtype=str, na_values="\\N", keep_default_na=False, quoting=3,
                         usecols=columns, chunksize=IMDB_CHUNK_ROWS)
    for chunk in reader:
        kept.append(chunk[chunk[key].isin(wanted)])
    return pd.concat(kept, ignore_index=True)


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------

def imdb(run_id: str) -> dict:
    """Keep the IMDb rows of dataset films, matched by the IMDb id Wikidata records for each film."""
    raw_dir = config.RAW_IMDB_DIR / run_id
    out_dir = config.CLEAN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    films = load_films(run_id)
    title_ids = set(films["imdb_id"].dropna())

    titles = _read_imdb(raw_dir / "title.basics.tsv.gz",
                        ["tconst", "titleType", "primaryTitle", "originalTitle", "startYear", "runtimeMinutes",
                         "genres"], "tconst", title_ids)
    ratings = _read_imdb(raw_dir / "title.ratings.tsv.gz", ["tconst", "averageRating", "numVotes"], "tconst",
                         title_ids)
    titles = titles.merge(ratings, on="tconst", how="left")
    log.info("imdb: %d of %d title ids found", len(titles), len(title_ids))
    crew = _read_imdb(raw_dir / "title.crew.tsv.gz", ["tconst", "directors", "writers"], "tconst", title_ids)
    principals = _read_imdb(raw_dir / "title.principals.tsv.gz",
                            ["tconst", "ordering", "nconst", "category", "job", "characters"], "tconst", title_ids)
    log.info("imdb: %d principal rows", len(principals))
    name_ids = set(principals["nconst"].dropna())
    for column in ("directors", "writers"):
        name_ids.update(nm for cell in crew[column].dropna() for nm in cell.split(","))
    names = _read_imdb(raw_dir / "name.basics.tsv.gz", ["nconst", "primaryName"], "nconst", name_ids)

    titles.to_parquet(out_dir / "imdb_title.parquet", index=False)
    crew.to_parquet(out_dir / "imdb_crew.parquet", index=False)
    principals.to_parquet(out_dir / "imdb_principal.parquet", index=False)
    names.to_parquet(out_dir / "imdb_name.parquet", index=False)
    report = {"films_with_an_imdb_id": int(films["imdb_id"].notna().sum()), "distinct_imdb_ids": len(title_ids),
              "ids_found_in_imdb": len(titles), "with_rating": int(titles["averageRating"].notna().sum()),
              "title_types": titles["titleType"].value_counts().to_dict(),
              "principal_rows": len(principals), "people": len(names)}
    (out_dir / "imdb_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _wikidata_credits(cache_dir: Path, film_qids: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Credit rows from Wikidata, and the people they name (qid, label, IMDb name id)."""
    roles = wikidata_statements(cache_dir, "cast_roles")
    roles["character_name"] = roles["roleName"].fillna(roles["roleLabel"])
    characters = (roles.dropna(subset=["character_name"]).drop_duplicates(["f", "v", "character_name"])
                  .groupby(["f", "v"])["character_name"].agg(" / ".join).reset_index())

    frames, people = [], []
    for kind in ["cast", *WIKIDATA_ROLES]:
        rows = wikidata_statements(cache_dir, kind)
        # Wikidata's "unknown value" comes back as a generated address, not an item.
        rows = rows[rows["f"].isin(film_qids) & rows["v"].fillna("").str.fullmatch(r"Q\d+")]
        people.append(rows[["v", "vLabel", "vLang", "vImdb"]])
        rows = rows.drop_duplicates(["f", "v"])
        if kind == "cast":
            rows = rows.merge(characters, on=["f", "v"], how="left")
        frames.append(pd.DataFrame({
            "movie_qid": rows["f"], "role": "cast" if kind == "cast" else WIKIDATA_ROLES[kind],
            "qid": rows["v"], "character_name": rows["character_name"] if kind == "cast" else None,
            "source": "wikidata"}))
    people = pd.concat(people, ignore_index=True)
    people["_english"] = people["vLang"] != "en"                 # False sorts first
    labels = people.dropna(subset=["vLabel"]).sort_values("_english").drop_duplicates("v").set_index("v")["vLabel"]
    imdb_ids = people[people["vImdb"].fillna("").str.match(IMDB_NAME_ID)].sort_values("vImdb")
    imdb_ids = imdb_ids.drop_duplicates("v").set_index("v")["vImdb"]
    person = pd.DataFrame({"qid": sorted(set(people["v"]))})
    person["name"] = person["qid"].map(labels)
    person["nm"] = person["qid"].map(imdb_ids)
    credits = pd.concat(frames, ignore_index=True)
    credits["name"] = credits["qid"].map(labels)
    return credits, person


def _wikipedia_credits(clean_dir: Path, link_qid: pd.Series, acceptable: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Credit rows from the articles, and studio/distributor rows.

    A link becomes a person id only when Wikidata says the page is a person
    (``acceptable``); otherwise the credit keeps the name alone.
    """
    cast = pd.read_parquet(clean_dir / "cast_wikipedia.parquet")
    crew = pd.read_parquet(clean_dir / "crew_wikipedia.parquet")

    def person_qid(links: pd.Series) -> pd.Series:
        qids = links.map(link_qid)
        return qids.where(qids.isin(acceptable))

    cast_rows = pd.DataFrame({
        "movie_qid": cast["qid"], "role": "cast", "qid": person_qid(cast["link"]), "name": cast["name"],
        "character_name": cast["character_name"], "billing_order": cast["billing_order"], "source": "wikipedia"})
    people = crew[~crew["role"].isin(COMPANY_ROLES)]
    detail = people["role"].where(people["role"].isin(WRITING_DETAILS))
    note = people["note"].str.lower().str.rstrip("s").where(lambda s: s.isin(WRITING_DETAILS))
    crew_rows = pd.DataFrame({
        "movie_qid": people["qid"], "role": people["role"].map(WIKIPEDIA_ROLES), "role_detail": detail.fillna(note),
        "qid": person_qid(people["link"]), "name": people["name"], "source": "wikipedia"})
    companies = crew[crew["role"].isin(COMPANY_ROLES)]
    company_rows = pd.DataFrame({
        "movie_qid": companies["qid"], "role": companies["role"], "company_qid": companies["link"].map(link_qid),
        "name": companies["name"], "note": companies["note"]}).drop_duplicates(["movie_qid", "role", "name"])
    return pd.concat([cast_rows, crew_rows], ignore_index=True), company_rows


def _imdb_credits(clean_dir: Path, imdb_to_qid: pd.DataFrame) -> pd.DataFrame:
    """Credit rows from IMDb principals and crew, one per dataset film sharing the IMDb id."""
    if not (clean_dir / "imdb_principal.parquet").exists():
        return pd.DataFrame(columns=CREDIT_COLUMNS)
    principals = pd.read_parquet(clean_dir / "imdb_principal.parquet")
    crew = pd.read_parquet(clean_dir / "imdb_crew.parquet")
    names = pd.read_parquet(clean_dir / "imdb_name.parquet").set_index("nconst")["primaryName"]

    def characters(cell: str | None) -> str | None:
        try:
            return " / ".join(json.loads(cell)) if isinstance(cell, str) else None
        except (ValueError, TypeError):
            return None

    kept = principals[principals["category"].isin(IMDB_CAST | IMDB_CREW)]
    is_cast = kept["category"].isin(IMDB_CAST)
    rows = [pd.DataFrame({
        "tconst": kept["tconst"], "role": kept["category"].where(~is_cast, "cast"), "nm": kept["nconst"],
        "character_name": kept["characters"].map(characters).where(is_cast),
        "billing_order": pd.to_numeric(kept["ordering"]).where(is_cast)})]
    for column, role in (("directors", "director"), ("writers", "writer")):
        listed = crew[["tconst", column]].dropna().assign(nm=lambda t: t[column].str.split(",")).explode("nm")
        rows.append(pd.DataFrame({"tconst": listed["tconst"], "role": role, "nm": listed["nm"]}))
    table = pd.concat(rows, ignore_index=True).merge(imdb_to_qid, on="tconst")
    table["name"] = table["nm"].map(names)
    table["source"] = "imdb"
    return table.drop(columns="tconst")


def other_labels(clean_dir: Path) -> pd.DataFrame:
    """One label per item that has no English label on Wikidata: columns ``label`` and ``language``, by qid."""
    file = clean_dir / "other_label.parquet"
    if not file.exists():
        return pd.DataFrame(columns=["label", "language"])
    picked = {qid: pick_label(list(zip(group["language"], group["label"])))
              for qid, group in pd.read_parquet(file).groupby("qid")}
    return pd.DataFrame.from_dict(picked, orient="index", columns=["label", "language"])


def _movie_table(films: pd.DataFrame, clean_dir: Path, cache_dir: Path, on_list: set[str]) -> pd.DataFrame:
    article = pd.read_parquet(clean_dir / "article.parquet").set_index("qid")
    movie = films[["qid", "title_en", "imdb_id", "enwiki_title"]].copy()
    index = movie["qid"]
    movie.insert(1, "title", None)
    movie.insert(2, "title_source", None)

    def from_article(column: str) -> pd.Series:
        return pd.Series(index.map(article[column]), index=movie.index)

    genres = wikidata_statements(cache_dir, "genre").dropna(subset=["vLabel"])
    genres = genres.drop_duplicates(["f", "vLabel"]).groupby("f")["vLabel"].agg(sorted)
    duration = pd.to_numeric(wikidata_statements(cache_dir, "duration").drop_duplicates("f").set_index("f")["v"],
                             errors="coerce")
    imdb_file = clean_dir / "imdb_title.parquet"
    imdb_title = (pd.read_parquet(imdb_file) if imdb_file.exists()
                  else pd.DataFrame(columns=["tconst", "primaryTitle", "startYear", "runtimeMinutes", "genres", "averageRating",
                                             "numVotes", "titleType"])).set_index("tconst")

    def from_imdb(column: str) -> pd.Series:
        return pd.Series(movie["imdb_id"].map(imdb_title[column]), index=movie.index)

    # A film with no English label on Wikidata still needs a title: its own article's name, then IMDb's
    # title, then a Wikidata label in another language. A link that leads to another page is not its name.
    article_title = movie["enwiki_title"].where(index.isin(article.index)).str.replace(r"\s*\([^()]*\)$", "", regex=True)
    movie["title"], movie["title_source"] = first_filled(
        ("wikidata", movie["title_en"]), ("wikipedia", article_title), ("imdb", from_imdb("primaryTitle")),
        ("wikidata_other_language", pd.Series(index.map(other_labels(clean_dir)["label"]), index=movie.index)))

    one_category_year = from_article("category_years").map(
        lambda years: int(years[0]) if _filled_list(years) and len(years) == 1 else pd.NA)
    movie["year"], movie["year_source"] = first_filled(
        ("wikidata", films["year"].astype("object")), ("wikipedia_infobox", from_article("infobox_year").astype("object")),
        ("wikipedia_category", one_category_year), ("imdb", pd.to_numeric(from_imdb("startYear")).astype("object")))
    movie["year"] = movie["year"].astype("Int64")

    movie["languages"], movie["languages_source"] = first_filled(
        ("wikidata", films["languages"].map(_filled_list)),
        ("wikipedia_infobox", from_article("infobox_languages").map(_filled_list)),
        ("wikipedia_category", from_article("category_languages").map(_filled_list)))
    movie["countries"], movie["countries_source"] = first_filled(
        ("wikidata", films["countries"].map(_filled_list)),
        ("wikipedia_infobox", from_article("infobox_countries").map(_filled_list)))
    for column in ("languages", "countries"):
        movie[column] = movie[column].map(lambda values: values if isinstance(values, list) else [])

    def minutes(column: pd.Series) -> pd.Series:
        numbers = pd.to_numeric(column, errors="coerce")
        return numbers.where((numbers >= 1) & (numbers <= MAX_RUNTIME_MINUTES)).round().astype("object")

    movie["runtime_minutes"], movie["runtime_source"] = first_filled(
        ("wikipedia_infobox", minutes(from_article("infobox_runtime_minutes"))),
        ("imdb", minutes(from_imdb("runtimeMinutes"))), ("wikidata", minutes(index.map(duration))))
    movie["runtime_minutes"] = movie["runtime_minutes"].astype("Int64")

    movie["original_title"] = from_article("native_name")
    movie["genres"] = index.map(genres).map(lambda values: values if isinstance(values, list) else [])
    movie["imdb_genres"] = from_imdb("genres").map(lambda cell: cell.split(",") if isinstance(cell, str) else [])
    movie["imdb_title_type"] = from_imdb("titleType")
    movie["imdb_rating"] = pd.to_numeric(from_imdb("averageRating"))
    movie["imdb_votes"] = pd.to_numeric(from_imdb("numVotes")).astype("Int64")
    movie["enwiki_revision_id"] = from_article("enwiki_revision_id").astype("Int64")
    movie["has_article"] = index.isin(article.index)
    movie["has_plot"] = from_article("plot_words").fillna(0) > 0
    movie["on_source_list"] = index.isin(on_list)
    return movie


def _derivations(clean_dir: Path, seed_dir: Path, movie: pd.DataFrame, link_qid: pd.Series,
                 items: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    film_qids = set(movie["qid"])
    film_year = movie.set_index("qid")["year"]
    item = items.set_index("qid")
    info = {qid: {"qid": qid, "is_film": True, "is_work": True, "is_human": False} for qid in film_qids}
    for qid, row in item[["is_film", "is_work", "is_human"]].iterrows():
        info.setdefault(qid, {"qid": qid, "is_film": bool(row["is_film"]),
                              "is_work": bool(row["is_work"] or row["is_film"]), "is_human": bool(row["is_human"])})

    statements = pd.read_parquet(clean_dir / "derivation_wikipedia.parquet")
    statements["target_qid"] = statements["target"].map(link_qid)
    edges, unresolved, stated_source, source_unknown = [], 0, {}, set()
    statements["via"] = statements["via"].fillna("") if "via" in statements else ""
    forward = statements[statements["forward"]].sort_values("position")
    for (qid, relation, evidence, sentence, via), group in forward.groupby(
            ["qid", "relation", "evidence", "sentence", "via"], sort=False):
        # "A sequel titled A, a remake of B": A derives from B, not this article's film.
        named = info.get(link_qid.get(via)) if via else None
        about = named["qid"] if named and named["is_film"] else qid
        candidates = [info[target] for target in group["target_qid"] if target in info and target not in (qid, about)]
        chosen = choose_source(candidates, relation)
        if chosen is None:
            unresolved += 1
            if relation == "remake" and about == qid:
                source_unknown.add((qid, sentence))
            continue
        edges.append((about, chosen["qid"], relation, evidence, sentence))
        if relation == "remake" and about == qid:
            stated_source[(qid, sentence)] = chosen["qid"]
    for row in statements[~statements["forward"]].itertuples():
        target = info.get(row.target_qid)
        # "A remake of A, which was also remade as B": B comes from A, not from this article's film.
        source = stated_source.get((row.qid, row.sentence), row.qid)
        # "... inspired A, which was remade as B": B comes from A, the film linked just before "which".
        via = info.get(link_qid.get(row.via)) if row.via else None
        if via and via["is_film"]:
            source = via["qid"]
        elif row.via or (row.qid, row.sentence) in source_unknown:
            # "A remake of the Bengali film Bodhu, which was also remade as B": B comes from a film with
            # no page here, not from this article's film.
            continue
        if target and target["is_film"] and row.target_qid not in (row.qid, source):
            edges.append((row.target_qid, source, row.relation, row.evidence, row.sentence))
    wikipedia_edges = pd.DataFrame(edges, columns=["derived_qid", "source_qid", "relation", "evidence", "sentence"])

    seed_edges = pd.read_parquet(seed_dir / "derivation_links_seed.parquet")[["derived_qid", "source_qid", "evidence"]]
    seed_edges = seed_edges.assign(relation="based_on", sentence=None)
    links = pd.concat([wikipedia_edges, seed_edges], ignore_index=True)
    links["_rank"] = links["relation"].map(RELATION_RANK)
    links = links.sort_values(["derived_qid", "source_qid", "_rank"])
    grouped = links.groupby(["derived_qid", "source_qid"], sort=False)
    merged = grouped[["relation", "sentence"]].first()
    merged["evidence"] = grouped["evidence"].agg(lambda values: ",".join(sorted(set(values))))
    merged = merged.reset_index()

    titles = {**item["title_en"].dropna().to_dict(), **movie.set_index("qid")["title_en"].dropna().to_dict()}
    years = {**item["year"].dropna().to_dict(), **film_year.dropna().to_dict()}
    merged["derived_title"] = merged["derived_qid"].map(titles)
    merged["source_title"] = merged["source_qid"].map(titles)
    merged["derived_year"] = merged["derived_qid"].map(years).astype("Int64")
    merged["source_year"] = merged["source_qid"].map(years).astype("Int64")
    merged["derived_in_dataset"] = merged["derived_qid"].isin(film_qids)
    merged["source_in_dataset"] = merged["source_qid"].isin(film_qids)
    merged["source_is_film"] = merged["source_qid"].map(lambda qid: info.get(qid, {}).get("is_film", False))
    # A source released after the film derived from it means the statement was read the wrong way round.
    merged["year_conflict"] = (merged["source_year"] > merged["derived_year"]).fillna(False)

    outside = (set(merged.loc[merged["source_is_film"], "source_qid"]) | set(merged["derived_qid"])) - film_qids
    foreign = [pd.read_parquet(seed_dir / name) for name in ("foreign_films_seed.parquet",
                                                             "foreign_films_from_lists.parquet")]
    foreign.append(items[items["qid"].isin(outside)])
    columns = ["qid", "title_en", "year", "languages", "countries", "imdb_id"]
    foreign_table = pd.concat([table[columns] for table in foreign]).drop_duplicates("qid")
    foreign_table = foreign_table[~foreign_table["qid"].isin(film_qids)].reset_index(drop=True)

    report = {
        "wikipedia_statements_naming_a_source": int(forward.groupby(["qid", "relation", "evidence", "sentence", "via"]).ngroups),
        "of_which_no_link_was_a_possible_source": unresolved,
        "links": len(merged),
        "links_by_relation": merged["relation"].value_counts().to_dict(),
        "links_where_the_source_is_a_film": int(merged["source_is_film"].sum()),
        "links_between_two_dataset_films": int((merged["derived_in_dataset"] & merged["source_in_dataset"]).sum()),
        "dataset_films_with_a_film_source": int(merged.loc[merged["derived_in_dataset"] & merged["source_is_film"],
                                                           "derived_qid"].nunique()),
        "links_with_a_year_conflict": int(merged["year_conflict"].sum()),
        "foreign_films": len(foreign_table),
        "foreign_films_with_no_country": int((foreign_table["countries"].str.len() == 0).sum()),
    }
    return merged, foreign_table, report


def labels(run_id: str) -> dict:
    """Fetch labels in any language for films and credited people that have no English label on Wikidata."""
    from .lists import _fetch_grouped
    clean_dir = config.CLEAN_DIR / run_id
    cache_dir = config.RAW_WIKIDATA_DIR / run_id
    films = load_films(run_id)
    _, people = _wikidata_credits(cache_dir, set(films["qid"]))
    untitled = set(films.loc[films["title_en"].isna(), "qid"])
    unnamed = set(people.loc[people["name"].isna(), "qid"])
    qids = sorted(untitled | unnamed, key=lambda qid: int(qid[1:]))
    rows = _fetch_grouped(qids, ["label_any"], "anylabel", cache_dir, seed.VALUES_BATCH_SIZE)["label_any"]
    table = pd.DataFrame(rows, columns=["f", "v", "vLang"]).rename(columns={"f": "qid", "v": "label", "vLang": "language"})
    table = table.dropna().drop_duplicates()
    table.to_parquet(clean_dir / "other_label.parquet", index=False)
    labelled = set(table["qid"])
    report = {"films_with_no_english_label": len(untitled),
              "films_labelled_in_another_language": len(untitled & labelled),
              "people_with_no_english_label": len(unnamed),
              "people_labelled_in_another_language": len(unnamed & labelled)}
    (clean_dir / "label_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def tables(run_id: str) -> dict:
    seed_dir = config.SEED_DIR / run_id
    clean_dir = config.CLEAN_DIR / run_id
    cache_dir = config.RAW_WIKIDATA_DIR / run_id
    films = load_films(run_id)
    film_qids = set(films["qid"])

    verification = pd.read_csv(seed_dir / "list_verification.csv", dtype=str, encoding="utf-8-sig")
    on_list = set(verification.loc[verification["status"].str.startswith("in_dataset"), "wikidata_id"].dropna())
    movie = _movie_table(films, clean_dir, cache_dir, on_list)

    lookup = pd.read_parquet(clean_dir / "link_lookup.parquet").dropna(subset=["qid"])
    link_qid = lookup.set_index("link")["qid"]
    link_page = lookup.drop_duplicates("qid").set_index("qid")["page"]
    items = pd.read_parquet(clean_dir / "linked_item.parquet")

    wikidata_rows, wikidata_people = _wikidata_credits(cache_dir, film_qids)
    other_names = other_labels(clean_dir)["label"]
    wikidata_rows["name"] = wikidata_rows["name"].fillna(wikidata_rows["qid"].map(other_names))
    people_qids = set(items.loc[items["is_human"], "qid"]) | set(wikidata_people["qid"])
    wikipedia_rows, companies = _wikipedia_credits(clean_dir, link_qid, people_qids)
    tconst_to_qid = movie.dropna(subset=["imdb_id"])[["imdb_id", "qid"]].rename(
        columns={"imdb_id": "tconst", "qid": "movie_qid"})
    imdb_rows = _imdb_credits(clean_dir, tconst_to_qid)

    qid_to_nm = {**items.dropna(subset=["imdb_name_id"]).set_index("qid")["imdb_name_id"].to_dict(),
                 **wikidata_people.dropna(subset=["nm"]).set_index("qid")["nm"].to_dict()}
    # Two Wikidata items sharing one IMDb name id: the older item (lower number) wins.
    nm_to_qid = {nm: qid for qid, nm in sorted(qid_to_nm.items(), key=lambda pair: int(pair[0][1:]), reverse=True)}

    rows = pd.concat([frame.reindex(columns=CREDIT_COLUMNS) for frame in (wikipedia_rows, wikidata_rows, imdb_rows)],
                     ignore_index=True)
    rows = rows[rows["movie_qid"].isin(film_qids)]
    labels_of = {**items.dropna(subset=["title_en"]).set_index("qid")["title_en"].to_dict(),
                 **wikidata_people.dropna(subset=["name"]).set_index("qid")["name"].to_dict()}
    rows = identify(rows, nm_to_qid, qid_to_nm, labels_of)
    # Taken off the table: pandas would try to store them inside every file written from it.
    aliases, learned_ids = rows.attrs.pop("aliases"), rows.attrs.pop("learned_imdb_ids")

    cast = merge_credits(rows[rows["role"] == "cast"], ["movie_qid", "credit_key"])
    cast["billing_order"] = cast["billing_order"].astype("Int64")
    cast = cast.rename(columns={"name": "person_name"}).drop(columns="credit_key")
    crew_rows = rows[rows["role"] != "cast"]
    crew = merge_credits(crew_rows, ["movie_qid", "role", "credit_key"])
    details = (crew_rows.dropna(subset=["role_detail"]).groupby(["movie_qid", "role", "credit_key"])["role_detail"]
               .agg(lambda values: ",".join(sorted(set(values)))).reset_index())
    crew = crew.merge(details, on=["movie_qid", "role", "credit_key"], how="left")
    crew = crew.rename(columns={"name": "person_name"}).drop(columns=["credit_key", "character_name", "billing_order"])

    identified = rows.dropna(subset=["person_id"])
    identified = identified.assign(_rank=identified["source"].map({"wikidata": 0, "wikipedia": 1, "imdb": 2}))
    person = (identified.sort_values("_rank").groupby("person_id")[["name", "qid", "nm"]].first().reset_index()
              .rename(columns={"qid": "wikidata_qid", "nm": "imdb_id"}))
    person["enwiki_title"] = person["wikidata_qid"].map(link_page)
    person["film_credits"] = person["person_id"].map(identified.groupby("person_id")["movie_qid"].nunique())

    derivation, foreign, derivation_report = _derivations(clean_dir, seed_dir, movie, link_qid, items)

    article = pd.read_parquet(clean_dir / "article.parquet")
    plot = article[(article["plot_words"] > 0) | (article["lead_text"].str.len() > 0)]
    plot = plot[["qid", "plot_text", "lead_text", "plot_words", "plot_heading", "enwiki_title", "enwiki_revision_id"]]
    plot = plot.rename(columns={"plot_words": "word_count"})

    dubbed_file = clean_dir / "dubbed_title_wikipedia.parquet"
    dubbed = (pd.read_parquet(dubbed_file) if dubbed_file.exists()
              else pd.DataFrame(columns=["qid", "enwiki_title", "language", "title", "sentence"]))
    dubbed = dubbed[dubbed["qid"].isin(film_qids)].rename(columns={"qid": "movie_qid"}).drop(columns="enwiki_title")

    outputs = {"movie": movie, "plot": plot, "person": person, "cast_credit": cast, "crew_credit": crew,
               "company_credit": companies, "person_alias": aliases, "derivation_link": derivation,
               "dubbed_title": dubbed,
               "foreign_film": foreign}
    for name, table in outputs.items():
        table.to_parquet(clean_dir / f"{name}.parquet", index=False)

    def source_counts(table: pd.DataFrame) -> dict:
        return table["sources"].value_counts().to_dict()

    report = {
        "run_id": run_id,
        "movies": len(movie),
        "movies_on_a_source_list": int(movie["on_source_list"].sum()),
        "movies_with_article": int(movie["has_article"].sum()),
        "movies_with_plot": int(movie["has_plot"].sum()),
        "movies_with_title": int(movie["title"].notna().sum()),
        "title_source": movie["title_source"].value_counts().to_dict(),
        "movies_with_year": int(movie["year"].notna().sum()),
        "year_source": movie["year_source"].value_counts().to_dict(),
        "movies_with_language": int((movie["languages"].str.len() > 0).sum()),
        "languages_source": movie["languages_source"].value_counts().to_dict(),
        "movies_with_runtime": int(movie["runtime_minutes"].notna().sum()),
        "runtime_source": movie["runtime_source"].value_counts().to_dict(),
        "movies_with_genre": int(((movie["genres"].str.len() > 0) | (movie["imdb_genres"].str.len() > 0)).sum()),
        "movies_with_imdb_rating": int(movie["imdb_rating"].notna().sum()),
        "people": len(person),
        "people_with_wikidata_id": int(person["wikidata_qid"].notna().sum()),
        "people_with_imdb_id_only": int(person["wikidata_qid"].isna().sum()),
        "duplicate_wikidata_people_merged": len(aliases),
        "imdb_ids_tied_to_a_person_by_their_films": learned_ids,
        "cast_credits": len(cast),
        "cast_credits_by_sources": source_counts(cast),
        "cast_credits_with_person_id": int(cast["person_id"].notna().sum()),
        "cast_credits_joined_on_a_similar_name": int(cast["similar_name"].sum()),
        "crew_credits_joined_on_a_similar_name": int(crew["similar_name"].sum()),
        "cast_credits_with_character": int(cast["character_name"].notna().sum()),
        "movies_with_cast": int(cast["movie_qid"].nunique()),
        "crew_credits": len(crew),
        "crew_credits_by_role": crew["role"].value_counts().to_dict(),
        "crew_credits_with_person_id": int(crew["person_id"].notna().sum()),
        "movies_with_director": int(crew.loc[crew["role"] == "director", "movie_qid"].nunique()),
        "cast_credits_with_no_name": int(cast["person_name"].isna().sum()),
        "crew_credits_with_no_name": int(crew["person_name"].isna().sum()),
        "company_credits": len(companies),
        "dubbed_titles": len(dubbed),
        "movies_with_a_dubbed_title": int(dubbed["movie_qid"].nunique()),
        "derivation": derivation_report,
    }
    (clean_dir / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the final clean tables.")
    parser.add_argument("step", choices=["imdb", "labels", "tables", "audit"])
    parser.add_argument("--run", default=dt.date.today().isoformat())
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run):
        parser.error("--run may contain only letters, digits, '-' and '_'")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps({"imdb": imdb, "labels": labels, "tables": tables, "audit": audit.run}[args.step](args.run), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
