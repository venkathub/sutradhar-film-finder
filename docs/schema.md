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
| Clean (silver) | `data/clean/<run>/` | Parsed, normalised tables below (Phase 3) |
| Gold | `data/gold/<run>/` | Validated tables plus train/eval splits (Phase 4) |

`<run>` is the run date (`YYYY-MM-DD`), so every build is a dated snapshot.

## Target tables (gold)

### movie
| Column | Type | Source | Notes |
|---|---|---|---|
| qid | string, PK | Wikidata | |
| title_en | string | Wikidata label | |
| original_title | string, nullable | Wikipedia infobox | Native-script title |
| year | int, nullable | Wikidata P577 | Earliest release year |
| languages | list of string | Wikidata P364 | |
| countries | list of string | Wikidata P495 | |
| genres | list of string | Wikidata P136 / IMDb | |
| runtime_minutes | int, nullable | Wikipedia infobox / IMDb | |
| imdb_id | string, nullable | Wikidata P345 | |
| imdb_rating, imdb_votes | float, int, nullable | IMDb `title.ratings` | |
| enwiki_title | string, nullable | Wikidata sitelink | |
| enwiki_revision_id | int, nullable | Wikipedia | Revision the plot was taken from |

### plot
| Column | Type | Notes |
|---|---|---|
| qid | string, PK, FK movie | |
| plot_text | string | Plot section, wiki markup removed |
| lead_text | string | Article lead paragraph (holds remake statements) |
| word_count | int | Used by quality rules |

### person
| Column | Type | Notes |
|---|---|---|
| person_id | string, PK | Wikidata QID when known, else `imdb:nm…` |
| name | string | |
| imdb_id | string, nullable | |

### cast_credit
| Column | Type | Notes |
|---|---|---|
| movie_qid | string, FK movie | |
| person_id | string, FK person | |
| character_name | string, nullable | From the Wikipedia Cast section or IMDb principals |
| billing_order | int, nullable | |
| source | string | `wikidata`, `wikipedia`, `imdb` |

### crew_credit
| Column | Type | Notes |
|---|---|---|
| movie_qid | string, FK movie | |
| person_id | string, FK person | |
| role | string | director, producer, writer, composer, cinematographer, editor |
| source | string | |

### derivation_link
One row per "film X is derived from work Y" statement.

| Column | Type | Notes |
|---|---|---|
| derived_qid | string, FK movie | Always an Indian film |
| source_qid | string | Indian film, foreign film, or a non-film work (novel, play) |
| relation | string | `remake`, `dub`, `adaptation`, `based_on` (unspecified) |
| source_is_film | bool | |
| evidence | string | `wikidata:P144`, `wikidata:P4969`, `wikipedia:lead`, `wikipedia:infobox` |

Rules checked in Phase 4: no cycles; a source film is not later than the film
derived from it; every remake chain resolves to a single root.

### foreign_film
Light record: `qid`, `title_en`, `year`, `languages`, `countries`, `imdb_id`.
No plot or cast.

## Attribution

Any exported dataset must credit English Wikipedia (CC BY-SA 4.0, share-alike)
and record the revision ID of each article used.
