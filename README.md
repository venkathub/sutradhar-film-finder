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
| 3. Parse and normalise | next | `data/clean/` |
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
uv run sutradhar-ingest wikipedia --run 2026-12-05   # article wikitext, about 20 min
uv run sutradhar-ingest imdb --run 2026-12-05        # six TSV files, about 2 GB
```

Every download is stored untouched under `data/raw/<source>/<run>/` and is
resumable: re-running a command skips what is already on disk. `data/` is not committed.

## Limitations

- Wikidata's "based on" links are sparse; most remake links will come from
  Wikipedia article text in Phase 3.
- About one in five seed films has no English Wikipedia article and so will
  have no plot.
- IMDb data is for personal, non-commercial use only.
