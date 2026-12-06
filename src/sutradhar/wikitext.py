"""Turn Wikipedia wikitext into plain text and simple structures.

Pure functions, no I/O. Wikitext nests (templates inside templates, links
inside image captions), so cleaning works from the inside out: resolve the
innermost template, replace it with text or nothing, and repeat.
"""

from __future__ import annotations

import html
import re
from typing import NamedTuple

COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
REFERENCE = re.compile(r"<ref\b[^>]*?/>|<ref\b[^>]*>.*?</ref\s*>", re.DOTALL | re.IGNORECASE)
DROPPED_TAGS = re.compile(r"<(gallery|math|timeline|score|imagemap)\b.*?</\1\s*>", re.DOTALL | re.IGNORECASE)
INNER_LINK = re.compile(r"\[\[(?!(?:File|Image|Category|Media)\s*:)([^\[\]|]*)(?:\|([^\[\]]*))?\]\]", re.IGNORECASE)
MEDIA_LINK = re.compile(r"\[\[(?:File|Image|Category|Media)\s*:[^\[\]]*\]\]", re.IGNORECASE)
EXTERNAL_LINK = re.compile(r"\[(?:https?:)?//\S+\s*([^\]]*)\]")
INNERMOST_TEMPLATE = re.compile(r"\{\{([^{}]*)\}\}")
TABLE = re.compile(r"\{\|.*?\|\}", re.DOTALL)
LINE_BREAK = re.compile(r"<br\s*/?\s*>", re.IGNORECASE)
HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
HEADING = re.compile(r"^(={2,6})[ \t]*(.+?)[ \t]*\1[ \t]*$", re.MULTILINE)
EMPTY_BRACKETS = re.compile(r"\(\s*[;,:]?\s*\)")
NOT_AN_ARTICLE = re.compile(r"^(?:(?:File|Image|Category|Media|Wikipedia|WP|Template|Help|Portal|Draft|User|Talk"
                            r"|Special|Wikt|Wiktionary|Commons):|:|(?-i:[a-z]{2,3}:))", re.IGNORECASE)
FIRST_LINK = re.compile(r"\[\[([^\[\]|#]+)(?:#[^\[\]|]*)?(?:\|[^\[\]]*)?\]\]")

# Templates whose text is worth keeping; every other template is dropped.
KEEP_FIRST = {"nowrap", "nobr", "no wrap", "small", "big", "abbr", "tooltip", "sic", "nobold", "noitalic",
              "avoid wrap", "main other", "nwr", "nw"}
KEEP_LAST = {"lang", "langx", "transl", "transliteration", "native name", "iast", "script", "nq"}
LIST_TEMPLATES = {"plainlist", "plain list", "unbulleted list", "ubl", "ubt", "ublist", "unbulleted", "hlist",
                  "flatlist", "flat list", "bulleted list", "cast listing", "cast list", "collapsible list", "ubli"}
DASHES = {"ndash", "snd", "spaced ndash", "spnd", "sndash", "mdash", "dash", "en dash", "em dash", "spaced en dash",
          "–", "—"}
MONEY_UNITS = {"c": "crore", "l": "lakh", "k": "thousand", "m": "million", "b": "billion"}


class Section(NamedTuple):
    heading: str        # as written, without the equals signs
    body: str           # wikitext up to the next heading of the same level, sub-headings included


def strip_noise(wikitext: str) -> str:
    """Remove what never holds content: comments, footnotes, galleries."""
    return DROPPED_TAGS.sub("", REFERENCE.sub("", COMMENT.sub("", wikitext)))


def template_parts(inner: str) -> tuple[str, list[str], dict[str, str]]:
    """Split a brace-free template body into (name, positional values, named values)."""
    pieces = inner.split("|")
    positional, named = [], {}
    for piece in pieces[1:]:
        key, separator, value = piece.partition("=")
        if separator and re.fullmatch(r"\s*[\w \-]+\s*", key) and not key.strip().isdigit():
            named[key.strip().lower()] = value.strip()
        else:
            positional.append((value if separator else piece).strip())
    return pieces[0].strip().lower().replace("_", " "), positional, named


def _render_template(inner: str, list_separator: str) -> str:
    name, positional, named = template_parts(inner)
    first = positional[0] if positional else ""
    if name in LIST_TEMPLATES:
        return list_separator.join(value for value in positional if value)
    if name in KEEP_FIRST:
        return first
    if name in KEEP_LAST or name.startswith("lang-") or name.startswith("lang "):
        return positional[-1] if positional else ""
    if name in DASHES:
        return " – "
    if name in ("trans", "translation", "translate", "lit", "literal translation", "literally"):
        return ("lit. " if name.startswith("lit") else "transl. ") + first if first else ""
    if name in ("convert", "cvt"):
        return " ".join(positional[:2])
    if name in ("inr", "inrconvert", "₹", "indian rupee", "rs"):
        unit = MONEY_UNITS.get(positional[1].lower(), "") if len(positional) > 1 else ""
        return f"₹{first} {unit}".strip() if first else "₹"
    if name in ("us$", "usd"):
        return f"US${first}"
    if name == "as of":
        return "as of " + " ".join(positional[:1])
    if name in ("circa", "c.", "c"):
        return "c. " + first
    if name in ("film date", "start date", "release date", "start date and age", "birth date", "date"):
        numbers = [value for value in positional if value.isdigit()]
        return "-".join(numbers[:3]) if numbers else first
    if name in ("'", "'s", "' \""):
        return "'" + ("s" if name == "'s" else "")
    if name in ("nbsp", "spaces", "space"):
        return " "
    if name == "!":
        return "|"
    return ""


def expand_templates(text: str, list_separator: str = ", ") -> str:
    """Replace every template with its text, innermost first; unknown templates vanish."""
    for _ in range(40):                              # nesting is never this deep; a guard, not a limit
        text, replaced = INNERMOST_TEMPLATE.subn(lambda match: _render_template(match.group(1), list_separator), text)
        if not replaced:
            break
    return drop_unresolved_templates(text) if "{{" in text else text


def drop_unresolved_templates(text: str) -> str:
    """Remove templates the innermost-first pass could not resolve.

    A stray single brace inside a template (``{dialogues}``) hides it from that
    pass. Braces are counted in pairs here; a template that never closes is
    dropped up to the end of its paragraph.
    """
    kept, depth, position = [], 0, 0
    while position < len(text):
        pair = text[position:position + 2]
        if pair == "{{":
            depth, position = depth + 1, position + 2
        elif pair == "}}" and depth:
            depth, position = depth - 1, position + 2
        else:
            if depth and text[position:position + 2] == "\n\n":
                depth = 0
            if not depth:
                kept.append(text[position])
            position += 1
    return "".join(kept)


def expand_templates_keeping_links(text: str, list_separator: str = ", ") -> str:
    """``expand_templates`` for text whose links must survive.

    A link's own pipe (``[[Soori (actor)|Soori]]``) would be read as a template
    separator, so link pipes are hidden while templates are resolved.
    """
    hidden = INNER_LINK.sub(lambda match: match.group(0).replace("|", "\x00"), text)
    return expand_templates(hidden, list_separator).replace("\x00", "|")


def unlink(text: str) -> str:
    """Replace links with their visible text and drop images and categories."""
    for _ in range(5):
        text, replaced = INNER_LINK.subn(lambda m: m.group(2) if m.group(2) is not None else m.group(1), text)
        if not replaced:
            break
    return EXTERNAL_LINK.sub(r"\1", MEDIA_LINK.sub("", text))


def plain_text(wikitext: str) -> str:
    """Readable text: no links, templates, tables, markup or footnotes. Paragraphs are kept."""
    text = expand_templates(unlink(strip_noise(wikitext)))
    text = TABLE.sub("", text)
    text = HTML_TAG.sub("", LINE_BREAK.sub(" ", text))
    text = HEADING.sub("", text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"^[*#:;]+[ \t]*", "", text, flags=re.MULTILINE)
    text = html.unescape(text).replace("\xa0", " ")
    text = EMPTY_BRACKETS.sub("", text)
    paragraphs = [re.sub(r"\s+", " ", paragraph).strip() for paragraph in re.split(r"\n\s*\n", text)]
    text = "\n\n".join(paragraph for paragraph in paragraphs if paragraph)
    return re.sub(r"\s+([,.;:])", r"\1", text)


def split_sections(wikitext: str) -> tuple[str, list[Section]]:
    """Return the lead and the top-level (``== Heading ==``) sections."""
    headings = [match for match in HEADING.finditer(wikitext) if len(match.group(1)) == 2]
    if not headings:
        return wikitext, []
    sections = []
    for number, match in enumerate(headings):
        end = headings[number + 1].start() if number + 1 < len(headings) else len(wikitext)
        sections.append(Section(match.group(2).strip(), wikitext[match.end():end]))
    return wikitext[:headings[0].start()], sections


def find_template(wikitext: str, name_pattern: str) -> str | None:
    """Body (between the braces) of the first template whose name matches, nesting respected."""
    start = re.search(r"\{\{\s*(?:" + name_pattern + r")\s*[|\n}]", wikitext, re.IGNORECASE)
    if not start:
        return None
    depth, position = 0, start.start()
    while position < len(wikitext) - 1:
        pair = wikitext[position:position + 2]
        if pair == "{{":
            depth, position = depth + 1, position + 2
        elif pair == "}}":
            depth, position = depth - 1, position + 2
            if depth == 0:
                return wikitext[start.start() + 2:position - 2]
        else:
            position += 1
    return None


def template_fields(body: str) -> dict[str, str]:
    """Named parameters of a template body, split only at top-level pipes."""
    pieces, depth, current, position = [], 0, [], 0
    while position < len(body):
        pair = body[position:position + 2]
        if pair in ("{{", "[["):
            depth += 1
        elif pair in ("}}", "]]"):
            depth -= 1
        if pair in ("{{", "[[", "}}", "]]"):
            current.append(pair)
            position += 2
            continue
        if body[position] == "|" and depth == 0:
            pieces.append("".join(current))
            current = []
        else:
            current.append(body[position])
        position += 1
    pieces.append("".join(current))
    fields = {}
    for piece in pieces[1:]:
        key, separator, value = piece.partition("=")
        if separator and value.strip():
            fields[key.strip().lower().replace(" ", "_")] = value.strip()
    return fields


def link_targets(wikitext: str) -> list[str]:
    """Page titles of every article link, in order."""
    targets = []
    for match in FIRST_LINK.finditer(wikitext):
        target = re.sub(r"\s+", " ", match.group(1).replace("_", " ")).strip()
        if target and not NOT_AN_ARTICLE.match(match.group(1).strip()):
            targets.append(target[:1].upper() + target[1:])
    return targets


def first_link_target(wikitext: str) -> str | None:
    """Page title of the first article link, or None."""
    targets = link_targets(wikitext)
    return targets[0] if targets else None
