# Sutradhar v2: phase plan

Last updated: 2026-12-05

## Goal

Build, from scratch, a dataset of Indian films with plot, cast and crew, then
an assistant that answers questions about those films in English and can find
a film's original: trace a remake or dub back to its source, and identify a
film from a vague plot description.

## Decisions

| Topic | Decision |
|---|---|
| Use | Personal learning project, non-commercial |
| Coverage | All Indian languages, all years. Must include every film mentioned in Wikipedia's "Lists of Indian films" and its sub-lists (requirement added 2026-12-05) |
| Foreign films | Light records only (title, year, language, country, IDs), when an Indian film derives from them |
| Q&A language | English only |
| Sources | Wikidata (structure), English Wikipedia (plot text, cast roles, remake statements), IMDb official TSV files (ratings, principals, alternate titles) |
| Plot source | English Wikipedia "Plot" section. IMDb's files contain no plots and its pages are not scraped |
| Answering | Look up the dataset first, then answer from the retrieved records |
| Pipeline | Plain re-runnable Python steps, each run a dated snapshot; no scheduler |
| Model | Fine-tune a small open model plus retrieval; not trained from scratch |
| Training | Online, on an Indian GPU cloud; provider chosen in Phase 6 (E2E Networks is the leading candidate, IndiaAI Compute Portal if eligible) |
| GPU budget | Rs 2,000 to 10,000 |

## Phases

| Phase | Where | Work | Exit criteria | Status |
|---|---|---|---|---|
| 0. Scope and schema | Local | Target tables, keys, layers, licences | [schema.md](schema.md) agreed | Done |
| 1. Seed list | Local | Every Indian film on Wikidata with QID, year, language, IMDb ID, Wikipedia title; "based on" links; light foreign film records | De-duplicated seed table with coverage counts | Done |
| 2. Raw ingestion | Local | Wikipedia article wikitext; Wikidata cast, crew, genre, runtime; IMDb TSV files. Stored untouched, resumable | Raw files on disk with revision IDs and a manifest per source | Done |
| 2L. List reconciliation | Local | Crawl [Lists of Indian films](https://en.wikipedia.org/wiki/Lists_of_Indian_films) and every sub-list it leads to (by language, year, decade); extract each film entry; resolve linked articles to Wikidata QIDs; add any film missing from the seed (marked `source = wikipedia_list`) and download its article, cast/crew and IMDb match. Entries with no article (red links, plain text) are kept as list-only records with the title, year, language, director and cast shown in the list row | Every film entry on those lists is either in the dataset with its article downloaded, or recorded as list-only; a reconciliation report gives counts per list and names anything unresolved | Required, before Phase 3 |
| 3. Parse and normalise | Local | Extract Plot section, lead paragraph, infobox, Cast section (actor and role); strip wiki markup; resolve people to one ID; mine remake/dub statements from article text; filter IMDb files to seed films | Clean tables: movie, plot, person, cast_credit, crew_credit, derivation_link | Next |
| 4. Quality and gold dataset | Local | Validation rules (plot length, year sanity, cast present); Wikipedia vs IMDb cast reconciliation; duplicate IMDb IDs; remake-chain checks (no cycles, source earlier than remake, one root); train/val/test split by film; dataset card with attribution | Parquet and JSONL release, quality report, known-gaps list | |
| 5. Search index and task data | Local (CPU) | Plot embedding index for "plot to film"; training examples as question + retrieved records to answer; held-out eval set per skill | Versioned index, training set and eval set | |
| 6. Fine-tune | Indian GPU cloud | Choose provider and base model; baseline (lookup + untuned model) first; LoRA fine-tune with checkpoints saved off the machine | Fine-tuned model compared against the baseline on the eval set | |
| 7. Evaluate and serve | Cloud, then local | Cast/plot Q&A accuracy, remake-root accuracy, plot-search hit rate, hallucination checks; small demo | Evaluation report and runnable demo | |

## Findings so far (run 2026-12-05)

- Seed: 33,500 Indian films; 27,150 have an English Wikipedia article, 29,101
  an IMDb ID.
- Wikidata holds only 269 film-to-film "based on" links, so most remake links
  must be mined from Wikipedia text in Phase 3.
- Wikidata cast: 106,694 rows across 25,139 films, but character names for
  only 1,997 films; the Wikipedia Cast section is the main source of roles.
- Raw ingestion: 27,090 Wikipedia articles (84 MB compressed), six IMDb files
  (1.96 GB), Wikidata credits (cast, crew, genre, runtime).
- 26,570 seed films have their own article. Another 580 have a Wikidata link
  that only redirects to a different page (a director's biography, a parent
  film); Phase 3 must treat these as having no article, or the wrong text
  would be stored as their plot.
- Early plot check on the first 1,248 articles: 73% have a plot-type section,
  median 184 words. Not a representative sample.
- 1,639 seed films have no English title and no English article.
- 22 IMDb IDs are shared by two Wikidata records; to resolve in Phase 4.

## Risks

- Plot coverage is uneven: older and smaller-language films often have a short
  article with no Plot section.
- Wikipedia text is CC BY-SA 4.0: attribution and share-alike apply to any
  exported dataset. IMDb data is personal-use only and is never redistributed.
- An earlier attempt in this repository (branch `main`) found that a QLoRA
  adapter lost to the prompted base model on 2 of 3 primary metrics. Phase 6
  should be designed to test something that attempt did not.
- No local GPU; Phases 0 to 5 run on CPU, Phase 6 needs rented GPU time.

## Open items

- Phase 2L list reconciliation: not started; must finish before Phase 3 parses articles.

- `is_indian_film()` inclusion rule: co-productions and film kinds (owner: you).
- Indian GPU provider and base model: decided in Phase 6.
