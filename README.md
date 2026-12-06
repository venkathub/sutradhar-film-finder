# Sutradhar (v2)

Indian movie dataset (plots, cast, crew, remake links) built from Wikidata,
English Wikipedia and IMDb's non-commercial files, plus a lookup-based Q&A
assistant that can also find a film's original. Personal learning project.

## Phases

| Phase | Status | Output |
|---|---|---|
| 0. Scope and schema | done | [docs/schema.md](docs/schema.md) |
| 1. Seed list | done | `data/seed/<run>/` |
| 2. Raw ingestion (Wikipedia, Wikidata cast/crew, IMDb) | done | `data/raw/` |
| 2L. Reconcile with Wikipedia's lists of Indian films | done | `data/seed/<run>/list_*`, `films_added_from_lists.parquet` |
| 3. Parse and normalise | in progress | `data/clean/<run>/` |
| 4. Quality checks and gold dataset | | `data/gold/` |
| 5. Search index and training data | | |
| 6. Fine-tune (Indian GPU cloud, chosen in this phase) | | |
| 7. Evaluate and serve | | |

## Usage

Requires [uv](https://docs.astral.sh/uv/); Python 3.12 is installed by it.

```bash
uv sync
uv run pytest
uv run sutradhar-seed            # builds data/seed/<today>/
uv run sutradhar-seed --run 2026-12-05   # re-use that run's cached raw data

# Phase 2: raw data for a seed run (each source can be run on its own)
uv run sutradhar-ingest credits --run 2026-12-05     # Wikidata cast, crew, genre
uv run sutradhar-ingest wikipedia --run 2026-12-05   # article wikitext, about 55 min
uv run sutradhar-ingest imdb --run 2026-12-05        # six TSV files, about 2 GB

# Phase 2L: add films named on Wikipedia's lists of Indian films (about 3 hours, rate-limited)
uv run sutradhar-lists all --run 2026-12-05
uv run sutradhar-ingest wikipedia --run 2026-12-05   # then fetch the added films' articles
uv run sutradhar-ingest credits --run 2026-12-05     # and their cast and crew
uv run sutradhar-lists resolve --run 2026-12-05      # again, to record which articles are saved

# Phase 3: parse and merge what was downloaded (network only for "links" and "linked-items")
uv run sutradhar-parse articles --run 2026-12-05     # lead, plot, infobox, cast, crew, remake statements, dubbed titles
uv run sutradhar-parse title-only --run 2026-12-05   # director and cast for films that are only a list row
uv run sutradhar-parse links --run 2026-12-05        # Wikidata ids of linked people and works (about 1 hour)
uv run sutradhar-parse linked-items --run 2026-12-05 # what each linked page is on Wikidata (about 1 hour)
uv run sutradhar-build imdb --run 2026-12-05         # keep the IMDb rows of dataset films
uv run sutradhar-build labels --run 2026-12-05       # other-language labels for films and people with no English label
uv run sutradhar-build tables --run 2026-12-05       # movie, plot, person, credits, derivation links, dubbed titles
uv run sutradhar-build audit --run 2026-12-05        # key checks and agreement between sources, over every row
```

Phase 2L also writes two files for checking the dataset by hand against Wikipedia:

- `data/seed/<run>/list_verification.csv`: one row per film per list page, with the
  list's URL, the title as shown on the list, a status, the dataset record it matched,
  the article's URL and whether that article has been downloaded (`article_downloaded`).
  Where a title has no accepted article but a film article of the same name exists,
  `possible_article_url` gives it for a person to judge.
- `data/seed/<run>/list_verification_summary.csv`: one row per list page with counts per status.

| Status | Meaning |
|---|---|
| `in_dataset` | Linked to a film already in the seed |
| `in_dataset_added_from_list` | Linked to a film the lists added |
| `in_dataset_matched_by_title`, `in_dataset_added_from_list_matched_by_title` | Not linked on the list, but the film's article was found by its name and confirmed by year or language |
| `title_only_unlinked` | Named on the list as plain text; no article |
| `title_only_red_link` | Linked to an article that does not exist |
| `title_only_links_to_other_page` | The link leads to something else, such as the director |
| `foreign_film_light_record` | A non-Indian film with a row on the list; kept in `foreign_films_from_lists.parquet`, not as an Indian film |

`list_mixes_countries = yes` marks rows on a list where at least a fifth of the linked
films are foreign (for example "List of Urdu films", which is mostly Pakistani). Title-only
rows on those lists may not be Indian films.

Every download is stored untouched under `data/raw/<source>/<run>/` and is
resumable: re-running a command skips what is already on disk. `data/` is not committed.

## Limitations

- Wikidata's "based on" links are sparse; most remake links will come from
  Wikipedia article text in Phase 3.
- About one in five films has no English Wikipedia article and so will
  have no plot. A further 21,030 films are named on Wikipedia's lists with no article at all;
  they are kept as title-only records.
- IMDb data is for personal, non-commercial use only.
