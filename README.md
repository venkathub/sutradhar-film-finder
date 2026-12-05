# moolam

Indian movie dataset (plots, cast, crew, remake links) built from Wikidata,
English Wikipedia and IMDb's non-commercial files, plus a lookup-based Q&A
assistant that can also find a film's original. Personal learning project.

*Moolam*: origin, source.

## Phases

| Phase | Status | Output |
|---|---|---|
| 0. Scope and schema | done | [docs/schema.md](docs/schema.md) |
| 1. Seed list | done | `data/seed/<run>/` |
| 2. Raw ingestion (Wikipedia, Wikidata cast/crew, IMDb) | next | `data/raw/` |
| 3. Parse and normalise | | `data/clean/` |
| 4. Quality checks and gold dataset | | `data/gold/` |
| 5. Search index and training data | | |
| 6. Fine-tune (Indian GPU cloud, chosen in this phase) | | |
| 7. Evaluate and serve | | |

## Usage

Requires [uv](https://docs.astral.sh/uv/); Python 3.12 is installed by it.

```bash
uv sync
uv run pytest
uv run moolam-seed            # builds data/seed/<today>/
uv run moolam-seed --run 2026-12-05   # re-use that run's cached raw data
```

Raw query responses are cached under `data/raw/wikidata/<run>/`; a run that is
interrupted resumes from the cache. `data/` is not committed.

## Limitations

- Wikidata's "based on" links are sparse; most remake links will come from
  Wikipedia article text in Phase 3.
- About one in five seed films has no English Wikipedia article and so will
  have no plot.
- IMDb data is for personal, non-commercial use only.
