# Phase 0: scope and schema

## Scope

| Item | Decision |
|---|---|
| Films | Every film on Wikidata whose country of origin is India, British Raj or Dominion of India; all languages, all years |
| Foreign films | Light records only, and only when an Indian film is derived from them |
| Text language | English (English Wikipedia plots, English Q&A) |
| Sources | Wikidata (CC0), English Wikipedia (CC BY-SA 4.0), IMDb non-commercial TSV files (personal use only) |
| Use | Personal learning project, not for redistribution with IMDb data |

The exact inclusion rule lives in `sutradhar.seed.is_indian_film`.

## Identity

The Wikidata QID is the primary key for films and people. IMDb IDs (`tt…`, `nm…`)
and the English Wikipedia title are stored as alternate keys. Titles are never
used to join tables: remakes and multi-language releases share titles.

## Layers

| Layer | Location | Content |
|---|---|---|
| Raw (bronze) | `data/raw/<source>/<run>/` | Untouched API/dump responses, never edited |
| Seed | `data/seed/<run>/` | Film list and Wikidata derivation links (Phase 1) |
| Clean (silver) | `data/clean/<run>/` | Parsed tables, then the merged tables below (Phase 3) |
| Gold | `data/gold/<run>/` | Validated tables plus train/eval splits (Phase 4) |

`<run>` is the run date (`YYYY-MM-DD`), so every build is a dated snapshot.

## Tables

Built in `data/clean/<run>/` by `sutradhar-build tables` (Phase 3); Phase 4
validates them into gold. Columns ending in `_source` say where a value came from.

### movie
One row per film that has a Wikidata item (34,461 in run 2026-12-05). A page named "List of ..." is never a film, whatever Wikidata types it as.

| Column | Type | Source | Notes |
|---|---|---|---|
| qid | string, PK | Wikidata | |
| title, title_source | string | Wikidata English label, else the film's own article name, else IMDb's title, else a Wikidata label in another language | Never empty. `wikidata_other_language` titles (1,521) are mostly in the native script |
| title_en | string, nullable | Wikidata English label | |
| original_title | string, nullable | Wikipedia infobox | Native-script title; rarely filled |
| year, year_source | int, nullable | Wikidata P577, else infobox, else the article's single "YYYY films" category, else IMDb | Earliest release year |
| languages, languages_source | list of string | Wikidata P364, else infobox, else article categories | |
| countries, countries_source | list of string | Wikidata P495, else infobox | |
| genres | list of string | Wikidata P136 | |
| imdb_genres | list of string | IMDb `title.basics` | Personal use only |
| runtime_minutes, runtime_source | int, nullable | Infobox, else IMDb, else Wikidata P2047 | Kept only between 1 and 900 |
| imdb_id | string, nullable | Wikidata P345 | |
| imdb_title_type | string, nullable | IMDb | `movie`, `short`, `tvMovie`, ... |
| imdb_rating, imdb_votes | float, int, nullable | IMDb `title.ratings` | |
| enwiki_title | string, nullable | Wikidata sitelink | |
| enwiki_revision_id | int, nullable | Wikipedia | Revision the text was taken from |
| has_article, has_plot | bool | | The film's own article was parsed; it has a plot section with text |
| on_source_list | bool | | Named on one of Wikipedia's lists of Indian films |

### plot
| Column | Type | Notes |
|---|---|---|
| qid | string, PK, FK movie | |
| plot_text | string | Plot section, wiki markup removed; empty when the article has none |
| lead_text | string | Article lead (holds remake statements) |
| word_count | int | Words in `plot_text`; used by quality rules |
| plot_heading | string, nullable | Heading the plot was under |
| enwiki_title, enwiki_revision_id | string, int | For attribution |

### person
Only people who could be identified.

| Column | Type | Notes |
|---|---|---|
| person_id | string, PK | Wikidata QID when known, else `imdb:nm…` |
| name | string | Wikidata label, else the name as written in the article, else IMDb's |
| wikidata_qid, imdb_id | string, nullable | |
| enwiki_title | string, nullable | The person's Wikipedia page, when a film article links to it |
| film_credits | int | Dataset films the person is credited on |

### cast_credit
One row per actor per film.

| Column | Type | Notes |
|---|---|---|
| movie_qid | string, FK movie | |
| person_id | string, nullable, FK person | Empty when the name has no link and no IMDb match in this film |
| person_name | string | Always filled |
| character_name | string, nullable | Wikipedia Cast section first, then Wikidata, then IMDb |
| billing_order | int, nullable | Position in the Wikipedia cast list, else IMDb's ordering |
| sources | string | Any of `wikipedia`, `wikidata`, `imdb`, comma-separated |
| similar_name | bool | The sources were joined on a slightly different spelling of the name |

### crew_credit
One row per person per role per film.

| Column | Type | Notes |
|---|---|---|
| movie_qid | string, FK movie | |
| person_id, person_name | as in cast_credit | |
| role | string | director, producer, writer, composer, cinematographer, editor, narrator |
| role_detail | string, nullable | For writers: `screenplay`, `story`, `dialogue` where the article says so |
| sources | string | |
| similar_name | bool | As in cast_credit |

### person_alias
A Wikidata item found to be a second item for a person already in `person`
(`alias_id`, `person_id`, `films_together`, `alias_films`). Credits use `person_id`.

### company_credit
Studios and distributors from the infobox: `movie_qid`, `role` (`studio`,
`distributor`), `company_qid` (nullable), `name`, `note`.

### Identity rule
A credit gets a person ID from, in order: the Wikidata item of the page the
name links to (only if Wikidata says that page is a person); the Wikidata item
holding the credit's IMDb name ID; the same name carrying an ID elsewhere in
the same film; an IMDb name ID. Names are compared with spacing, dots and
accents removed, and the same role is tried before the whole film. Two
Wikidata items that films show to be one person are joined (`person_alias`).
A credit only IMDb gives is then joined to the one credit in the film that
fits: a spelling at least 88% alike or the same words in another order; the
same character played by compatible names; or the only unmatched name on each
side of one crew role (`similar_name = true`). The full rules are in
[PLAN.md](PLAN.md). Names alone are never matched across films.

### derivation_link
One row per pair "film X is derived from work Y".

| Column | Type | Notes |
|---|---|---|
| derived_qid | string | The later film |
| source_qid | string | Indian film, foreign film, or a non-film work (novel, play) |
| derived_title, source_title, derived_year, source_year | | For reading and for the year rule |
| relation | string | `remake`, `dub`, `adaptation`, `based_on` (unspecified); the most specific one stated |
| source_is_film | bool | |
| derived_in_dataset, source_in_dataset | bool | A foreign remake of an Indian film has `derived_in_dataset = false` |
| evidence | string | Any of `wikidata:P144`, `wikidata:P4969`, `wikipedia:lead`, `wikipedia:infobox`, `wikipedia:section` |
| sentence | string, nullable | The Wikipedia sentence the link was read from |
| year_conflict | bool | The source is dated after the derived film: the statement was probably misread |

How a Wikipedia statement becomes a link: the links after "remake of" or
"dubbed from" are read in order and the first that Wikidata types as a film is
the source; after "based on" or "adaptation of", the first that is any creative
work. People, languages and places are never a source. Films named after
"remade as" are each derived from the article's film.

Rules checked in Phase 4: no cycles; a source film is not later than the film
derived from it; every remake chain resolves to a single root.

### dubbed_title
A title the film was released under when dubbed into another language, read
from sentences such as "dubbed into Hindi as *Title*" in the article.

| Column | Type | Notes |
|---|---|---|
| movie_qid | string, FK | |
| language | string, nullable | Language of the dubbed version; the last one named before the title |
| title | string | Only quoted or italic titles are read |
| sentence | string | The sentence it was read from |

A dubbed version is rarely a film of its own on Wikipedia, so it is stored as
another name of the original film rather than as a `derivation_link`.

### foreign_film
Light record for a film outside the dataset that a list or a derivation link
names: `qid`, `title_en`, `year`, `languages`, `countries`, `imdb_id`. No plot or cast.

### title_only_film, title_only_credit
Films named on a list with no article and no Wikidata item. Key `film_id` is
`list:<hash of title, language, year>`. Director, cast and genre come from the
list row. Kept apart from `movie` because nothing confirms their identity.

## Attribution

Any exported dataset must credit English Wikipedia (CC BY-SA 4.0, share-alike)
and record the revision ID of each article used.
