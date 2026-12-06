"""Phase 3: parse downloaded film articles into clean tables.

``articles`` reads every saved article that belongs to a film in the dataset
and writes, under ``data/clean/<run>/``:

- ``article.parquet``         one row per film: lead, plot, infobox facts, revision id
- ``cast_wikipedia.parquet``  one row per actor per film, with the character played
- ``crew_wikipedia.parquet``  one row per infobox credit (director, producer, ...)
- ``derivation_wikipedia.parquet``  remake / adaptation statements found in the text

A saved page is used only when its Wikidata id is the film's own. Some films'
Wikidata link redirects to another page (the director, a parent film); those
pages carry a different id and are skipped, so their text is never stored as
the film's plot.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import re
from collections import Counter
from typing import NamedTuple

import pandas as pd

from . import config, seed, wikipedia
from . import wikitext as wt

log = logging.getLogger(__name__)

# Section headings that hold the story, best first.
PLOT_HEADINGS = ["plot", "plot summary", "synopsis", "plot synopsis", "story", "storyline", "summary", "premise",
                 "plot outline", "outline"]
CAST_HEADING = re.compile(r"^(cast|cast and crew|cast and characters|starring|main cast|voice cast|credits)\b",
                          re.IGNORECASE)
# Infobox parameter -> crew role.
CREW_FIELDS = {
    "director": "director", "producer": "producer", "writer": "writer", "screenplay": "screenplay",
    "story": "story", "dialogue": "dialogue", "music": "composer", "cinematography": "cinematographer",
    "editing": "editor", "narrator": "narrator",
}
COMPANY_FIELDS = {"studio": "studio", "production_companies": "studio", "distributor": "distributor"}
CAST_SEPARATOR = re.compile(r"\s+[Aa]s\s*[,:]?\s+|\s+[–—-]\s+|\s*\.{3,}\s*|\s*…\s*|\s*:\s+"
                            r"|\s+in\s+(?=an?\s|the\s|song\b|item\b|\d)|\s+for\s+(?=an?\s|(?i:cameo|special|guest))"
                            r"|,\s+(?=[a-z])")              # "Nagesh, the hero's friend"
STYLED_AS = re.compile(r"\s*(?:<[^>]+>|'{2,})\s*as\s*(?:<[^>]+>|'{2,})\s*", re.IGNORECASE)
SEVERAL_PEOPLE = re.compile(r"\s*,\s*(?:and\s+)?(?![^\[]*\]\])|\s+and\s+(?![^\[]*\]\])")
# "Music: Ilaiyaraaja" inside a Cast section is a crew line, not an actor.
CREW_LABEL = re.compile(r"^(?:art |music |sound |production |costume |dance |stunt |story |screenplay )?"
                        r"(?:direct|produc|music|lyric|edit|design|cinematograph|choreograph|screenplay|story|dialogue"
                        r"|songs?$|score|playback|singers?$|costume|make-?up|stunts?|banner|studio|camera|photograph|written)",
                        re.IGNORECASE)
NOT_A_PERSON = re.compile(r"^(see below|see cast|various|unknown|n/?a|tba|none|uncredited|and others?|others"
                          r"|etc\.?|songs?|scores?|background scores?|bgm|original scores?|lyrics|music|dialogues?"
                          r"|screenplay|story)\s*:?\s*$", re.IGNORECASE)
ROLE_CONTINUES = re.compile(r"(^|\s)(as|roles?|role as|roles as)$", re.IGNORECASE)
# Links that are never the work a film derives from.
NOT_A_SOURCE = re.compile(r"\b(language|cinema|film industry)$|^(Hindi|Tamil|Telugu|Kannada|Malayalam|Bengali|Marathi"
                          r"|Gujarati|Punjabi|Odia|Oriya|Bhojpuri|Assamese|Urdu|English|Bollywood|Tollywood|Kollywood"
                          r"|Remake|Film|India|Novel|Play \(theatre\)|Short story|\d{4} in film|\d{4})$", re.IGNORECASE)
TRAILING_NOTE = re.compile(r"\s*\(([^()]*)\)\s*$")
YEAR = re.compile(r"(?<!\d)(1[89]\d\d|20[0-3]\d)(?!\d)")
MINUTES = re.compile(r"(\d{2,3})(?:\.\d+)?\s*(?:min|minutes|mins|')", re.IGNORECASE)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z'\[\"(])")
MAX_NAME_LENGTH = 80
LEFTOVER_MARKUP = re.compile(r"[\[\]{}|=<>]")      # a name still holding wiki syntax was not read correctly

# Statements about where a film comes from. ``forward`` means the linked work is the
# source of this film; otherwise the linked films are derived from this one.
DERIVATION_PATTERNS = [
    (re.compile(r"\b(?:official |unofficial |uncredited |loose |faithful )?remake of\b", re.IGNORECASE), "remake", True),
    (re.compile(r"\bremade\b", re.IGNORECASE), "remake", False),
    (re.compile(r"\b(?:film |screen |cinematic )?adaptation of\b|\badapted from\b", re.IGNORECASE), "adaptation", True),
    (re.compile(r"\b(?:loosely |partly |partially )?(?:based|inspired) (?:up)?on\b|\binspired by\b", re.IGNORECASE),
     "based_on", True),
    (re.compile(r"\bdubbed (?:version|from)\b", re.IGNORECASE), "dub", True),
]


# "dubbed into Hindi as ''Title''": the title must be quoted or italic, or its end cannot be told.
DUBBED = re.compile(r"\bdubbed\b", re.IGNORECASE)
VOICE_DUBBING = re.compile(r"\bdubbed (?:by|for)\b|\bvoice[- ]dubbed\b|\bdubbed (?:his|her|their) ", re.IGNORECASE)
OTHER_VERSION = re.compile(r"\b(?:remade|remake|remakes|adapted|sequel|prequel)\b", re.IGNORECASE)
DUBBED_TITLE = re.compile(
    r"\b(?:as|titled|entitled|title|name|named|called)\s*[:,]?\s*(?:''+\"?|\"|“)(?P<title>[^'\"“”\n]{2,80}?)(?:\"?''+|\"|”)",
    re.IGNORECASE)
LANGUAGES = ("Hindi|Tamil|Telugu|Kannada|Malayalam|Bengali|Marathi|Gujarati|Punjabi|Odia|Oriya|Assamese|Bhojpuri|Urdu"
             "|Tulu|Konkani|Nepali|Sinhala|Sanskrit|Rajasthani|Chhattisgarhi|Maithili|Meitei|Manipuri|English|Mandarin"
             "|Chinese|Japanese|Korean|Russian|French|German|Spanish|Arabic|Indonesian|Malay|Thai|Burmese")
LANGUAGE = re.compile(rf"\b({LANGUAGES})\b")
ITALIC = re.compile(r"''+([^'\n]{2,80}?)''+")
LOOK_BACK = 60          # letters before "dubbed" that may hold the language ("The Telugu dubbed version ...")


RELATIVE_CLAUSE = re.compile(r"\b(?:which|that)\b[^.;]*$", re.IGNORECASE)
APPOSITION = re.compile(r"['\"\s]*(?:\(\d{4}\))?\s*,\s*(?:(?:an?|the|itself|also)\s+)*")
COMPARISON = re.compile(r"\b(?:after|following|like|unlike|than|besides|similar to)\b", re.IGNORECASE)
# "a remake of Kanamachhi, of which some scenes were used in [[another film]]": the source is named before this.
CLAUSE_ABOUT_THE_SOURCE = re.compile(r",?\s+(?:(?:of|in|from|for|to)\s+)?(?:which|whose)\b", re.IGNORECASE)
MAX_GAP_TO_RELATIVE_CLAUSE = 60


class Person(NamedTuple):
    name: str
    link: str | None        # the Wikipedia page the name links to
    note: str | None        # a trailing bracket, such as "dialogues"


class CastMember(NamedTuple):
    name: str
    link: str | None
    character: str | None


class DubbedTitle(NamedTuple):
    language: str | None    # the language of the dubbed version, when the sentence names one
    title: str
    sentence: str


class Derivation(NamedTuple):
    relation: str           # remake | adaptation | based_on | dub
    forward: bool           # True: this film derives from ``target``; False: ``target`` derives from this film
    target: str             # linked page title
    position: int           # 1 for the first link after the statement; later links are less likely the work meant
    evidence: str           # wikipedia:lead | wikipedia:infobox | wikipedia:section
    sentence: str
    via: str | None = None  # the page linked just before the statement, when the statement is about that page


# --------------------------------------------------------------------------
# Pure helpers (unit tested)
# --------------------------------------------------------------------------

def find_plot(sections: list[wt.Section]) -> tuple[str | None, str]:
    """Return (heading, plain text) of the story section, or (None, "")."""
    by_heading = {section.heading.lower().strip(): section for section in reversed(sections)}
    for wanted in PLOT_HEADINGS:
        if wanted in by_heading:
            section = by_heading[wanted]
            return section.heading, wt.plain_text(section.body)
    return None, ""


def split_people(value: str) -> list[Person]:
    """People named in an infobox value, whichever list style it uses."""
    text = wt.expand_templates_keeping_links(wt.strip_noise(value), list_separator="\n")
    items = [re.sub(r"^[*#:;]+\s*", "", item).strip() for item in wt.LINE_BREAK.sub("\n", text).split("\n")]
    items = [item for item in items if item]
    if len(items) == 1 and "," in wt.unlink(items[0]) and "(" not in wt.unlink(items[0]):
        items = [item.strip() for item in re.split(r",(?![^\[]*\]\])", items[0]) if item.strip()]
    people = []
    for item in items:
        name = wt.plain_text(item)
        note = None
        if match := TRAILING_NOTE.search(name):
            note, name = match.group(1).strip() or None, name[:match.start()].strip()
        name = name.strip(" ,;:")
        if name and len(name) <= MAX_NAME_LENGTH and not NOT_A_PERSON.match(name) and not LEFTOVER_MARKUP.search(name):
            people.append(Person(name, wt.first_link_target(item), note))
    return people


def split_role(item: str) -> tuple[str, str | None, bool]:
    """Split a cast line into (actor wikitext, role wikitext, split at a colon).

    The split is at the first separator outside a link or bracket. With a
    colon the order is not fixed ("Actor: Role" or "Role: Actor"), so the side
    holding the only link is taken as the actor.
    """
    for match in CAST_SEPARATOR.finditer(item):
        left, right = item[:match.start()], item[match.end():]
        if left.strip() and left.count("[[") <= left.count("]]") and left.count("(") <= left.count(")"):
            at_colon = ":" in match.group(0)
            if at_colon and "[[" not in left and right.lstrip().startswith("[["):
                left, right = right, left
            return left, right, at_colon
    return item, None, False


def looks_like_names(pieces: list[str]) -> bool:
    """Whether every piece reads as a person's name: a few capitalised words, nothing else."""
    for piece in pieces:
        words = wt.plain_text(piece).split()
        if not 1 <= len(words) <= 4 or not all(word[:1].isupper() and "'" not in word for word in words):
            return False
    return True


def clean_name(wikitext: str) -> str:
    """A person's name without trailing notes such as "(cameo)" or "(actor)"."""
    name = wt.plain_text(wikitext).strip(" ,;:")
    while match := TRAILING_NOTE.search(name):
        name = name[:match.start()].strip(" ,;:")
    return name


def is_name(name: str) -> bool:
    return (bool(name) and len(name) <= MAX_NAME_LENGTH and not name.endswith(":") and not NOT_A_PERSON.match(name)
            and not name.lower().startswith("as ") and not LEFTOVER_MARKUP.search(name))


def parse_cast(section_body: str) -> list[CastMember]:
    """Actors and the characters they play, from a Cast section's bulleted lines."""
    members: list[CastMember] = []
    roles_open = False          # the last actor's roles are listed on the indented lines below
    for line in wt.strip_noise(section_body).splitlines():
        match = re.match(r"^\s*(?:\{\{[^|{}]*\|)?\s*([*#]+)\s*(.+?)\s*$", line)
        if not match:
            continue
        item = match.group(2)
        # "{{plainlist|* Actor}}" on one line: the closing braces belong to the list, not the item.
        while item.endswith("}}") and item.count("}}") > item.count("{{"):
            item = item[:-2].rstrip()
        item = wt.expand_templates_keeping_links(item).strip()
        item = STYLED_AS.sub(" as ", item)                    # "<small>as</small>", "''as''"
        if len(match.group(1)) > 1 and roles_open and members:
            # "* Actor in a triple role as" followed by "** Role" lines.
            role = wt.plain_text(item).strip(" ,;:.")
            members[-1] = members[-1]._replace(character=" / ".join(filter(None, (members[-1].character, role))) or None)
            continue
        actor_text, role_text, at_colon = split_role(item)
        name = clean_name(actor_text)
        if (at_colon and CREW_LABEL.match(name)) or not is_name(name):
            continue
        character = wt.plain_text(role_text) if role_text else ""
        # A link left open at the line's end, or braces closing a column layout: the role ends there.
        character = re.split(r"\[\[|\]\]|\{\{|\}\}", character)[0].strip(" ,;:.")
        character = re.sub(r"^as\s+", "", character, flags=re.IGNORECASE)
        roles_open = not character or bool(ROLE_CONTINUES.search(character))
        if character and roles_open:
            character = ""                                    # "a triple role as": the roles follow
        several = [piece for piece in SEVERAL_PEOPLE.split(actor_text) if piece.strip()]
        if not character and not role_text and len(several) >= 3 and looks_like_names(several):
            # "A, B, C and D" on one line with no role: one credit each.
            people = [(clean_name(piece), wt.first_link_target(piece)) for piece in several]
            members += [CastMember(person, link, None) for person, link in people if is_name(person)]
            roles_open = False
            continue
        members.append(CastMember(name, wt.first_link_target(actor_text), character or None))
    return members


def runtime_minutes(value: str) -> int | None:
    match = MINUTES.search(wt.plain_text(value))
    minutes = int(match.group(1)) if match else None
    return minutes if minutes and 1 <= minutes <= 900 else None


def first_year(value: str) -> int | None:
    match = YEAR.search(wt.expand_templates(wt.strip_noise(value)))
    return int(match.group(1)) if match else None


def plain_list(value: str) -> list[str]:
    """Infobox values such as language or country, as a list of names."""
    return [person.name for person in split_people(value)]


def find_derivations(wikitext: str, evidence: str) -> list[Derivation]:
    """Remake and adaptation statements in a piece of text, with the pages they link to."""
    text = wt.expand_templates_keeping_links(wt.MEDIA_LINK.sub("", wt.strip_noise(wikitext)))
    text = wt.TABLE.sub("", re.sub(r"\s+", " ", text))
    found, seen = [], set()
    for sentence in SENTENCE_END.split(text):
        for pattern, relation, forward in DERIVATION_PATTERNS:
            matches = list(pattern.finditer(sentence))
            for number, match in enumerate(matches):
                # Each statement owns the text up to the next statement of its kind in the sentence.
                end = matches[number + 1].start() if number + 1 < len(matches) else len(sentence)
                after = sentence[match.end():end]
                aside = (CLAUSE_ABOUT_THE_SOURCE if forward else COMPARISON).search(after)
                if aside:
                    after = after[:aside.start()]          # "... remade in Indonesian after [[Drishyam]]": not a remake
                targets = [target for target in wt.link_targets(after) if not NOT_A_SOURCE.search(target)]
                # A statement can be about the work named just before it rather than the article's film:
                # "inspired [[A]], which was remade as [[B]]", "a sequel titled [[A]], a remake of [[B]]".
                via = None
                before = list(wt.FIRST_LINK.finditer(sentence[:match.start()]))
                gap = sentence[before[-1].end():match.start()] if before else ""
                if before and len(gap) <= MAX_GAP_TO_RELATIVE_CLAUSE and (
                        RELATIVE_CLAUSE.search(gap) or (forward and APPOSITION.fullmatch(gap))):
                    via = (wt.link_targets(before[-1].group(0)) or [None])[0]
                # A source is one work, but the first link is often its author or language, so keep a few.
                for position, target in enumerate(targets if not forward else targets[:3], 1):
                    if (relation, forward, target) not in seen:
                        seen.add((relation, forward, target))
                        found.append(Derivation(relation, forward, target, position, evidence,
                                                wt.plain_text(sentence)[:400], via))
    return found


def find_dubbed_titles(wikitext: str, own_titles: tuple[str, ...] = ()) -> list[DubbedTitle]:
    """Titles a film was released under when dubbed into another language.

    Only the part of a sentence after "dubbed" and before any mention of a
    remake is read, so "dubbed in Telugu as A and remade in Kannada as B" gives A
    alone. The language is the last one named before the title; with
    "respectively", languages and titles are paired in order. A sentence that
    names another work before "dubbed" is about that work and is skipped.
    """
    text = wt.unlink(wt.expand_templates_keeping_links(wt.MEDIA_LINK.sub("", wt.strip_noise(wikitext))))
    text = wt.HTML_TAG.sub("", wt.TABLE.sub("", text))
    own = {title.casefold() for title in own_titles if title}
    found, seen = [], set()
    for line in text.split("\n"):
        if not DUBBED.search(line):
            continue
        for sentence in SENTENCE_END.split(line):
            start = DUBBED.search(sentence)
            if not start or VOICE_DUBBING.search(sentence):
                continue
            head = sentence[:start.start()]
            remake = OTHER_VERSION.search(head)             # "remade as ''A'' and dubbed as ''B''" is still about this film
            named_before = {name.strip().casefold() for name in ITALIC.findall(head[:remake.start()] if remake else head)}
            if named_before - own:
                continue
            begin = max(0, start.start() - LOOK_BACK)
            # Read from the last remake mention before "dubbed" up to the next one after it.
            earlier = [match.end() for match in OTHER_VERSION.finditer(sentence[begin:start.start()])]
            begin += earlier[-1] if earlier else 0
            later = OTHER_VERSION.search(sentence, start.end())
            part = sentence[begin:later.start() if later else len(sentence)]
            offset = start.start() - begin
            titles = [(match.group("title"), LANGUAGE.findall(part[:match.start()])[-1:])
                      for match in DUBBED_TITLE.finditer(part, offset)]
            if "respectively" in part:
                # "dubbed into Tamil and Malayalam as ''A'' and ''B'' respectively": pair them in order.
                names, languages = ITALIC.findall(part[offset:]), LANGUAGE.findall(part)
                if len(names) == len(languages) > 1:
                    titles = [(name, [language]) for name, language in zip(names, languages)]
            for title, language in titles:
                title = title.strip(" ,.;:")
                key = title.casefold()
                if title and key not in own and key not in seen:
                    seen.add(key)
                    found.append(DubbedTitle(language[0] if language else None, title, wt.plain_text(sentence)[:400]))
    return found


def parse_article(wikitext: str, page_title: str = "") -> dict:
    """Everything this project takes from one film article."""
    cleaned = wt.strip_noise(wikitext)
    lead, sections = wt.split_sections(cleaned)
    plot_heading, plot_text = find_plot(sections)
    infobox_body = wt.find_template(cleaned, r"infobox[ _]+(?:film|hollywood cartoon|animated film)")
    infobox = wt.template_fields(infobox_body) if infobox_body else {}

    cast = []
    for section in sections:
        if CAST_HEADING.match(section.heading):
            cast = parse_cast(section.body)
            break
    starring = split_people(infobox.get("starring", ""))
    crew = [(role, person) for field, role in CREW_FIELDS.items() for person in split_people(infobox.get(field, ""))]
    companies = [(role, person) for field, role in COMPANY_FIELDS.items()
                 for person in split_people(infobox.get(field, ""))]

    derivations = find_derivations(lead, "wikipedia:lead")
    if "based_on" in infobox:
        sources = [target for target in wt.link_targets(infobox["based_on"]) if not NOT_A_SOURCE.search(target)]
        derivations += [Derivation("based_on", True, target, position, "wikipedia:infobox",
                                   wt.plain_text(infobox["based_on"])[:400])
                        for position, target in enumerate(sources[:3], 1)]
    for section in sections:
        if re.match(r"^(remakes?|other versions|adaptations?|dubbed versions?)\b", section.heading, re.IGNORECASE):
            derivations += find_derivations(section.body, "wikipedia:section")

    category_years, category_languages = _category_evidence(wikitext)
    own_titles = (page_title, re.sub(r"\s*\([^()]*\)$", "", page_title), wt.plain_text(infobox.get("name", "")))
    return {
        "lead_text": wt.plain_text(lead),
        "plot_heading": plot_heading,
        "plot_text": plot_text,
        "plot_words": len(plot_text.split()),
        "has_infobox": bool(infobox),
        "infobox_name": wt.plain_text(infobox.get("name", "")) or None,
        "native_name": wt.plain_text(infobox.get("native_name", "")) or None,
        "infobox_year": first_year(infobox.get("released", "")),
        "infobox_runtime_minutes": runtime_minutes(infobox.get("runtime", "")),
        "infobox_languages": plain_list(infobox.get("language", "")),
        "infobox_countries": plain_list(infobox.get("country", "")),
        "infobox_budget": wt.plain_text(infobox.get("budget", "")) or None,
        "infobox_gross": wt.plain_text(infobox.get("gross", "")) or None,
        "category_years": sorted(category_years),
        "category_languages": sorted(category_languages),
        "section_headings": [section.heading for section in sections],
        "cast": cast, "starring": starring, "crew": crew, "companies": companies, "derivations": derivations,
        "dubbed_titles": find_dubbed_titles(cleaned, own_titles),
    }


def _category_evidence(wikitext: str) -> tuple[set[int], set[str]]:
    from .lists import article_evidence          # one definition of what categories say
    return article_evidence(wikitext)


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------

def articles(run_id: str) -> dict:
    raw_dir = config.RAW_WIKIPEDIA_DIR / run_id
    out_dir = config.CLEAN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    films = seed.dataset_films(run_id)
    film_qids = set(films["qid"])
    with_article = int(films["enwiki_title"].notna().sum())

    article_rows, cast_rows, crew_rows, derivation_rows, dubbed_rows = [], [], [], [], []
    seen: set[str] = set()
    batch_files = sorted(raw_dir.glob("*batch*_[0-9]*.json.gz"))
    for number, batch_file in enumerate(batch_files):
        for page in wikipedia.iter_pages(batch_file):
            qid = page["qid"]
            if not page["wikitext"] or qid not in film_qids or qid in seen:
                continue
            seen.add(qid)
            parsed = parse_article(page["wikitext"], page["title"])
            base = {"qid": qid, "enwiki_title": page["title"]}
            listed = {(member.name.casefold()) for member in parsed["cast"]}
            for order, member in enumerate(parsed["cast"], 1):
                cast_rows.append({**base, "billing_order": order, "name": member.name, "link": member.link,
                                  "character_name": member.character, "found_in": "cast_section"})
            # Infobox "starring" names missing from the Cast section (or all of them when there is none).
            extra = [person for person in parsed["starring"] if person.name.casefold() not in listed]
            for order, person in enumerate(extra, len(parsed["cast"]) + 1):
                cast_rows.append({**base, "billing_order": order, "name": person.name, "link": person.link,
                                  "character_name": None, "found_in": "infobox_starring"})
            for role, person in parsed["crew"] + parsed["companies"]:
                crew_rows.append({**base, "role": role, "name": person.name, "link": person.link, "note": person.note})
            for derivation in parsed["derivations"]:
                derivation_rows.append({**base, **derivation._asdict()})
            for dubbed in parsed["dubbed_titles"]:
                dubbed_rows.append({**base, **dubbed._asdict()})
            article_rows.append({
                **base, "enwiki_revision_id": page["revid"], "revision_timestamp": page["timestamp"],
                **{key: value for key, value in parsed.items()
                   if key not in ("cast", "starring", "crew", "companies", "derivations", "dubbed_titles")},
                "cast_section_members": len(parsed["cast"]), "starring_members": len(parsed["starring"]),
            })
        if number % 100 == 0:
            log.info("parse: file %d of %d", number + 1, len(batch_files))

    article_table = pd.DataFrame.from_records(article_rows)
    for column in ("infobox_year", "infobox_runtime_minutes", "enwiki_revision_id"):
        article_table[column] = article_table[column].astype("Int64")
    cast_table = pd.DataFrame.from_records(cast_rows)
    crew_table = pd.DataFrame.from_records(crew_rows)
    derivation_table = pd.DataFrame.from_records(derivation_rows)
    article_table.to_parquet(out_dir / "article.parquet", index=False)
    cast_table.to_parquet(out_dir / "cast_wikipedia.parquet", index=False)
    crew_table.to_parquet(out_dir / "crew_wikipedia.parquet", index=False)
    derivation_table.to_parquet(out_dir / "derivation_wikipedia.parquet", index=False)
    dubbed_table = pd.DataFrame.from_records(dubbed_rows, columns=["qid", "enwiki_title", "language", "title", "sentence"])
    dubbed_table.to_parquet(out_dir / "dubbed_title_wikipedia.parquet", index=False)

    has_plot = article_table["plot_words"] > 0
    cast_per_film = cast_table.groupby("qid")
    report = {
        "run_id": run_id,
        "films_in_dataset": len(films),
        "films_with_a_wikipedia_link": with_article,
        "films_with_their_own_article_parsed": len(article_table),
        "films_whose_link_leads_to_another_page": with_article - len(article_table),
        "with_infobox": int(article_table["has_infobox"].sum()),
        "with_lead_text": int((article_table["lead_text"].str.len() > 0).sum()),
        "with_plot": int(has_plot.sum()),
        "plot_headings": dict(Counter(article_table.loc[has_plot, "plot_heading"].str.lower()).most_common(12)),
        "plot_words_median": int(article_table.loc[has_plot, "plot_words"].median()),
        "plots_under_50_words": int((has_plot & (article_table["plot_words"] < 50)).sum()),
        "with_cast": int(cast_per_film.ngroups),
        "with_cast_section": int((article_table["cast_section_members"] > 0).sum()),
        "cast_rows": len(cast_table),
        "cast_rows_with_character": int(cast_table["character_name"].notna().sum()),
        "cast_rows_linked_to_a_person_page": int(cast_table["link"].notna().sum()),
        "with_director": int(crew_table.loc[crew_table["role"] == "director", "qid"].nunique()),
        "crew_rows_by_role": dict(Counter(crew_table["role"]).most_common()),
        "with_infobox_year": int(article_table["infobox_year"].notna().sum()),
        "with_runtime": int(article_table["infobox_runtime_minutes"].notna().sum()),
        "with_native_name": int(article_table["native_name"].notna().sum()),
        "derivation_statements": len(derivation_table),
        "derivation_statements_by_kind": dict(Counter(
            derivation_table["relation"] + ("" if derivation_table.empty else "")
            + derivation_table["forward"].map({True: " (source of this film)", False: " (made from this film)"}))),
        "films_with_a_derivation_statement": int(derivation_table["qid"].nunique()),
        "dubbed_titles": len(dubbed_table),
        "films_with_a_dubbed_title": int(dubbed_table["qid"].nunique()),
        "dubbed_titles_with_language": int(dubbed_table["language"].notna().sum()),
    }
    (out_dir / "parse_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def links(run_id: str) -> dict:
    """Resolve every page the parsed tables link to (people, companies, source works) to a Wikidata id.

    Uses the same title-keyed store as the list reconciliation, so it can be
    interrupted and re-run; only titles not asked before are requested.
    """
    from .lists import lookup_titles
    out_dir = config.CLEAN_DIR / run_id
    wanted: set[str] = set()
    for name in ("cast_wikipedia", "crew_wikipedia"):
        wanted.update(pd.read_parquet(out_dir / f"{name}.parquet", columns=["link"])["link"].dropna())
    wanted.update(pd.read_parquet(out_dir / "derivation_wikipedia.parquet", columns=["target"])["target"])
    found = lookup_titles(wanted, config.RAW_WIKIPEDIA_LINKS_DIR / run_id)
    table = pd.DataFrame.from_records(
        [{"link": title, "page": hit["page"], "qid": hit["qid"], "missing": hit["missing"]}
         for title, hit in found.items() if title in wanted], columns=["link", "page", "qid", "missing"])
    table.to_parquet(out_dir / "link_lookup.parquet", index=False)
    report = {"links_asked": len(wanted), "links_answered": len(table),
              "pages_that_exist": int((~table["missing"]).sum()), "with_wikidata_id": int(table["qid"].notna().sum())}
    (out_dir / "link_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse downloaded articles into clean tables.")
    parser.add_argument("step", choices=["articles", "links", "title-only", "linked-items"])
    parser.add_argument("--run", default=dt.date.today().isoformat())
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run):
        parser.error("--run may contain only letters, digits, '-' and '_'")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from .linked import describe
    from .listrows import title_only
    step = {"articles": articles, "links": links, "title-only": title_only, "linked-items": describe}[args.step]
    print(json.dumps(step(args.run), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
