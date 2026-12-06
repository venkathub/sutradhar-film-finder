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
| Coverage | Wikipedia's "Lists of Indian films" and its sub-lists are the source of truth for which films are Indian films (decided 2026-12-05). Every film named there must be in the dataset, with its title at minimum. All Indian languages, all years |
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
| 2L. List reconciliation | Local | Crawl [Lists of Indian films](https://en.wikipedia.org/wiki/Lists_of_Indian_films) and every Indian sub-list it leads to (by language, year, decade, up to 3 links deep); take the film title from each table row or list item; resolve linked articles to Wikidata QIDs; add any film missing from the seed (`source = wikipedia_list`, with the lists that name it) and download its article and cast/crew. Rows with no article of their own (plain text, red links, links to another page) are kept as list-only records with title, list language and list year; the row's director and cast stay in the saved list wikitext for Phase 3 | Every film entry on those lists is either in the dataset with its article downloaded, or recorded as list-only; a reconciliation report gives counts per list | Done |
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

### Phase 2L: list reconciliation

- 824 Indian list pages found from the root list (1 root, 731 one link away, 88 two, 4 three). 35 are linked but not written yet on Wikipedia and 11 are pure index pages, so 778 hold film entries.
- Films on those lists that the dataset holds: 25,995, of which 25,032 were already in the seed. **Added: 963** (907 linked from a list, 56 found by title, see below), all with an English article, now downloaded. Almost all have no country, language or year on Wikidata, which is why the country-based seed missed them; only 52 have a year and 640 an IMDb ID there. Each carries `listed_on`, the lists that name it.
- Dataset is now 34,463 films (33,500 seed + 963); 27,533 have their own downloaded article.
- 428 foreign films are linked from the lists (225 Pakistani, 126 American, 44 Bangladeshi among them); 391 have a row of their own on a list, the rest are mentions such as a remake source. They are kept as light records in `foreign_films_from_lists.parquet` (title, year, country, language, IMDb ID, article title, the lists naming them), not as Indian films. 90 have no year on Wikidata.
- Ten lists mix countries (at least five foreign films making up a fifth or more of the films they link to): "List of Urdu films", "List of Sindhi-language films", "List of Punjabi films before 2000", "List of Punjabi films of the 2000s", "List of highest-grossing Bengali films", "List of highest-grossing animated films in India" and the box office number-one lists for 2022 to 2025. Their 1,378 title-only rows carry `list_mixes_countries = true`, since such a row has no country of its own and may not be an Indian film. Which of them are Indian has not been checked row by row.
- **Title-only entries** (a film named on a list with no article of its own): 22,615 rows, 21,030 distinct by title and language (14,780 plain text, 7,486 red links, 349 linking to another page such as the director). Stored in `list_only_entries.parquet` with list language, list year, how the title was found and, for 2,072 rows, a `possible_article`.
- 8,468 seed films are on none of these lists; they stay in the dataset.
- Wikidata credits for the added films are thin (cast grew by 92 films); their cast will come mainly from the article text in Phase 3.

Cross-check against the source lists (2026-12-05):

- Crawl: of 2,910 other film-list pages linked from the Indian lists, one was Indian and had been missed ("List of Hyderabadi-language films"); it is now included. The rest are other countries' or worldwide lists.
- Years: every per-year list that exists is captured with no gaps for Hindi (1920-2028), Marathi (1920-2026), Tamil and Telugu (1940-2027), Kannada and Malayalam (1960-2027), Bengali, Gujarati, Punjabi, Bhojpuri, Tulu. Earlier years for those languages are on decade lists, also captured. Odia and Meitei have years with no list page on Wikipedia.
- Rows: the first extractor (first italic text per table row) missed about 4,000 entries on lists that do not italicise titles or are not tables. The extractor now also reads the table's Title/Film/Movie-name column, bold-italic titles, tables with a shared year cell, and bulleted or numbered items. An independent count of table rows on film lists gives 50,619 rows, 50,365 captured (99.5%).
- Still not captured: 1,737 rows or items. Most are not films (year headings, per-year count tables, people on "film families" lists, series names). Known real misses: about 28 rows on "List of Bodo-language films" whose year cell is absent, and a handful of rows per list on a few year lists.
- Extraction was verified by counts and by reading samples of each capture path, not by checking every row by hand.
- For checking by hand: `data/seed/<run>/list_verification.csv` (55,960 rows over 777 list pages: list URL, title as shown, status, matched record, article URL, `article_downloaded`) and `list_verification_summary.csv` (counts per list page). Statuses are explained in the README.

Article check for entries without a usable link (2026-12-06):

- Every entry that did not link to a film (24,026) was looked up on Wikipedia under its likely article names: `X (YYYY Lang film)`, `X (YYYY film)`, `X (Lang film)`, `X (film)`, `X`. Of 104,308 names asked, 8,367 exist.
- A found article is accepted only with evidence, taken from Wikidata and from the article's own categories (`Category:2024 films`, `Category:Kannada-language films`): a name carrying the year is accepted unless the languages disagree; a name carrying the language unless the years disagree; a bare name needs the year to fit within one year, or, on a list with no years, the language to agree.
- **631 entries were tied to an article this way** (561 to seed films, 70 to added films); 56 films were new to the dataset. A sample of 100 accepted matches was read and none looked wrong; this is a sample, not a full check.
- 2,072 further rows have a film article of the same name that was not accepted, kept as `possible_article`. A breakdown before the category evidence was added showed about two thirds were a different film (another year or language); the rest lack evidence either way.
- The remaining title-only rows have no English Wikipedia article under any of those names. Articles under a different spelling are not found by this method.
- All 25,995 dataset films named on the lists have their article downloaded (`article_downloaded = yes` on 32,933 rows of the verification file).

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

- Source-of-truth consequences, to apply when Phase 2L resumes: (1) add an `on_source_list` flag to every film; (2) the 8,468 Wikidata-seed films that are on no list are kept but flagged `on_source_list = false`, so the gold dataset can include or exclude them; (3) a film linked from a list row counts as Indian because the list says so, which replaces the country guess in `is_indian_list_film()` for row entries (films only mentioned in notes or prose still need the country check).

- Phase 3 must parse director and cast for the 22,615 title-only rows from the saved list wikitext, and de-duplicate them (the same film can appear on a year list and a decade list).
- `is_indian_list_film()` in `src/sutradhar/lists.py` treats a listed film with no country on Wikidata as Indian; review alongside `is_indian_film()`.

- `is_indian_film()` inclusion rule: co-productions and film kinds (owner: you).
- Indian GPU provider and base model: decided in Phase 6.
