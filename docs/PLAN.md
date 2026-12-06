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
| 3. Parse and normalise | Local | Extract Plot section, lead paragraph, infobox, Cast section (actor and role); strip wiki markup; resolve people to one ID; mine remake/dub statements from article text; filter IMDb files to seed films | Clean tables: movie, plot, person, cast_credit, crew_credit, derivation_link, dubbed_title | Done |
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
- Films on those lists that the dataset holds: 25,993, of which 25,032 were already in the seed. **Added: 961** (905 linked from a list, 56 found by title, see below; two "List of ..." pages that Wikidata types as films are not counted), all with an English article, now downloaded. Almost all have no country, language or year on Wikidata, which is why the country-based seed missed them; only 52 have a year and 640 an IMDb ID there. Each carries `listed_on`, the lists that name it.
- Dataset is now 34,461 films (33,500 seed + 961); 27,531 have their own downloaded article.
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
- For checking by hand: `data/seed/<run>/list_verification.csv` (55,942 rows over 777 list pages: list URL, title as shown, status, matched record, article URL, `article_downloaded`) and `list_verification_summary.csv` (counts per list page). Statuses are explained in the README.

Article check for entries without a usable link (2026-12-06):

- Every entry that did not link to a film (24,026) was looked up on Wikipedia under its likely article names: `X (YYYY Lang film)`, `X (YYYY film)`, `X (Lang film)`, `X (film)`, `X`. Of 104,308 names asked, 8,367 exist.
- A found article is accepted only with evidence, taken from Wikidata and from the article's own categories (`Category:2024 films`, `Category:Kannada-language films`): a name carrying the year is accepted unless the languages disagree; a name carrying the language unless the years disagree; a bare name needs the year to fit within one year, or, on a list with no years, the language to agree.
- **631 entries were tied to an article this way** (561 to seed films, 70 to added films); 56 films were new to the dataset. A sample of 100 accepted matches was read and none looked wrong; this is a sample, not a full check.
- 2,072 further rows have a film article of the same name that was not accepted, kept as `possible_article`. A breakdown before the category evidence was added showed about two thirds were a different film (another year or language); the rest lack evidence either way.
- The remaining title-only rows have no English Wikipedia article under any of those names. Articles under a different spelling are not found by this method.
- All 25,993 dataset films named on the lists have their article downloaded (`article_downloaded = yes` on 32,914 rows of the verification file).

### Phase 3: parsing and merging (done, 2026-12-06)

Completion check (2026-12-06), after the first build: every table was tested for unique keys, credits pointing at missing films or people, self-links, leftover wiki markup and missing titles. It found and fixed:

- Two list pages ("List of Indian films of 2027", "List of Indonesian films of 2022") that Wikidata types as films; removed in the list step, so the dataset is 34,461 films.
- 884 character names ending in a broken footnote template, and two lead texts holding a raw infobox. No plot, lead, name or character text holds wiki markup now.
- 1,641 films with no title; all now have one.
- Wikidata "unknown value" cast entries stored as people; removed.
- A credit joined to one of two IMDb people of the same name; no longer joined.
- Dubbed versions gave 1 link; their titles are now a table of their own.

Parsed tables, written to `data/clean/<run>/`:

- **Articles** (`article.parquet`): 27,531 films have their own article and all were parsed. The 580 films whose Wikidata link leads to another page are skipped by comparing the page's Wikidata ID with the film's, so no wrong text is stored.
- **Plot**: 19,029 films (69% of those with an article) have plot text, median 200 words; 2,638 of these are under 50 words. 1,195 more have a Plot heading that is empty or marked "no plot". Headings accepted: Plot, Synopsis, Premise, Plot summary, Story, Summary, Storyline.
- **Cast** (`cast_wikipedia.parquet`): 380,670 rows over 27,152 films; 73% carry a character name and 71% link to the actor's page. Names in the infobox "starring" field that are absent from the Cast section are added without a character.
- **Crew** (`crew_wikipedia.parquet`): from the infobox; 27,093 films have a director. Roles: director, producer, writer, screenplay, story, composer, cinematographer, editor, narrator, plus studio and distributor.
- **Infobox facts**: release year for 27,178 films, runtime for 15,258, native-script title for only 202.
- **Remake and source statements** (`derivation_wikipedia.parquet`): 18,252 candidate links over 7,564 films, from the lead, the infobox "based on" field and "Remakes" sections. 2,742 films state what they are a remake of; for 2,336 of them a linked source is already a film in the dataset. Up to three links are kept per statement because the first is often the author or language; choosing the right one needs the Wikidata type of each link (next step).
- **Title-only films** (`title_only_film.parquet`, `title_only_credit.parquet`): the 22,615 rows collapse to 22,071 distinct films by title, language and year. Director read for 17,736 and cast for 17,383, from the other cells of the list row. Coverage is high for Hindi, Tamil, Telugu, Bengali, Odia (over 90%) and low for Gujarati, Punjabi, Meitei (under 50%), whose lists are not tables with those columns.
- **Dubbed titles** (`dubbed_title_wikipedia.parquet`): 1,425 titles over 1,132 films, read from sentences such as "dubbed into Hindi as *Title*"; 1,403 carry the language. Only quoted or italic titles are read; a sentence that names another work before "dubbed", or is about a voice artist, is skipped; text after a remake mention is not read.
- The wikitext cleaner is written in this project (`wikitext.py`), not a library. It resolves templates from the inside out and keeps the text of about 40 known templates; any other template is dropped.

Linked pages:

- 32,741 distinct page titles are linked from cast, crew and remake statements; 27,695 exist and resolve to 23,627 Wikidata items. Wikidata types them as 15,607 people, 5,085 films and 746 other creative works (novels, plays, series); 141 have no type.

IMDb (`imdb_*.parquet`, personal use only, never redistributed):

- 29,624 of the 29,718 distinct IMDb IDs on dataset films are in IMDb's files; 23,423 have a rating. 494 are not typed `movie` there (314 shorts, the rest television or video). 439,983 principal rows and 94,468 people belong to those films.

Final tables (`sutradhar-build tables`; columns in [schema.md](schema.md)):

- **movie**: 34,461 films; 25,993 are on a source list (`on_source_list`), 27,531 have their article, 19,029 a plot. Every film has a `title`: 32,820 from the Wikidata English label, 2 from the article name, 118 from IMDb, 1,521 from a Wikidata label in another language (almost all in the native script, not transliterated). Year known for 33,981 (29,047 from Wikidata, 4,451 from the infobox, 47 from the article's category, 436 from IMDb); language for 33,341; runtime for 23,595 (15,258 infobox, 8,243 IMDb, 94 Wikidata); a genre for 26,371.
- **cast_credit**: 445,254 rows over 32,403 films; 81% carry a person ID. By source: Wikipedia only 171,291; Wikipedia and IMDb 124,151; all three 59,146; IMDb only 55,843; Wikipedia and Wikidata 21,478; Wikidata only 6,726; Wikidata and IMDb 6,619.
- **crew_credit**: 246,692 rows; 31,981 films have a director (29,199 one, 2,296 two). 85% carry a person ID.
- **person**: 93,152 identified people: 19,105 with a Wikidata ID, 74,047 known only by an IMDb name ID. `person_alias` lists 303 Wikidata items found to be a second item for a person already present.
- **company_credit**: 37,546 studio and distributor rows.
- **derivation_link**: 5,058 links (3,047 remake, 1,714 based on, 296 adaptation, 1 dub). 4,077 have a film as source; 3,136 join two dataset films; 3,811 dataset films have a film source. 143 links come from Wikidata alone and 363 are stated by both. A statement is read as being about the film named just before it when the sentence says so ("a sequel titled A, a remake of B"; "A, which was remade as B"), a source is not taken from a "which" clause that follows it, a film named after "after" or "like" is a comparison and not a remake, and a remake of a source with no page is dropped instead of being given to the article's film. These rules came from checking the Drishyam films and removed 218 links and added 103; of 56 removed links that were read, 55 were wrong or named the source's own source, and 1 was correct (Patala Bhairavi from Kasi Majilee Kathalu, replaced by the second source in the same sentence). Of 22 added links read, 19 were right; the 3 wrong ones come from "remade in Tamil as A, in Bengali as B" after a "which" (B is given to the film before "which") and from "the Kannada remake of X, Y".
- **dubbed_title**: 1,425 titles over 1,132 films (see above). A sample of 40 was read: all 40 were titles of the right film; in 2 the language was one of several named.
- **foreign_film**: 1,124 light records (list films plus remake sources and foreign remakes); 12 have no country on Wikidata.

How credits are merged:

- A credit gets a person ID from the Wikidata item its name links to (only if Wikidata types that page as a person), else from the item holding its IMDb name ID, else from an IMDb name ID alone. The same name from two sources inside one film is one credit. Names are never matched across films.
- An ID is adopted from the same name in the same film, in the same role first, so an actor and a director of one name each keep their own.
- Wikidata often holds two items for one person (the one a Wikipedia page links to, and one made from IMDb). When a film shows the same name under two items from different sources, they are joined: everywhere if they meet in a quarter or more of the rarer item's films (303 items), otherwise in that film only, keeping the item Wikidata or IMDb gives over a bare page link.
- An IMDb name ID matched by name to one Wikidata person in two or more films, whose Wikidata name fits, is that person in every film (1,084 IDs).
- Wikipedia and IMDb often spell a name differently. Inside one film, a credit only IMDb gives is joined to a credit IMDb does not give when exactly one candidate fits and one of these holds: the same words in another order or a spelling at least 88% alike; the same character played, by names of which one contains the other or that are 80% alike; the only unmatched name on each side of one crew role, with names that fit the same way (or, for director, cinematographer, editor and composer, share a word of five letters or more and otherwise start alike). 6,494 cast and 15,092 crew rows were joined this way and carry `similar_name = true`. One name under two IMDb IDs in a film is joined to neither.
- Character name is taken from Wikipedia first, then Wikidata, then IMDb.

How remake links are read:

- After "remake of", the first linked page that Wikidata types as a film is the source; after "based on" or "adaptation of", the first that is a creative work. 2,575 statements had no such link (mostly "based on" a person's life, an event or an unlinked book) and give no link.
- In "a remake of A, which was also remade as B", B is recorded as coming from A.
- In "inspired A, which was remade as B", B is likewise recorded as coming from A.
- 92 links have a source dated after the derived film (`year_conflict`). Samples show two causes: a sentence about a sequel or a later film read as a source, and wrong years on Wikidata. They are kept and flagged for Phase 4.

Limits:

- 19% of cast rows have a name only (no link on Wikipedia and no IMDb match in that film).
- Spelling variants further apart than the rules allow stay as two credits, so a film can list one person twice (IMDb-only cast rows: 55,843; see the content check below for how many are likely missed).
- A person with a Wikidata item but no IMDb ID there, credited on IMDb under an ID, is one person across films only once two films match them by name; 484 IMDb IDs still sit on two people.
- IMDb rows attach to every dataset film that shares the IMDb ID (22 IDs are shared by two Wikidata records).
- Title-only films (22,071) stay in `title_only_film` and `title_only_credit`, apart from `movie`.
- One film can hold the same name under two different IDs (383 cast names): one source lists two people of that name, or the name stands under two IMDb IDs. They stay as two credits.
- 37 credits have an ID but no name (people with no label on Wikidata in any language, or absent from IMDb's name file).
- 34 pairs of films each name the other as their source; most are a "was remade as" sentence read from both articles. For Phase 4's cycle check.
- Dubbed titles written without quotes or italics are not read, and Hindi dubs released only on television or YouTube are often not in the article at all.
- Checked by counts over every row, unit tests (62) and reading samples (below), not row by row. Known weak spots from parsing remain: de-duplication of title-only films is by exact title, so spelling variants of one film stay separate; a film on a decade list with no year and on a year list counts twice.

### Phase 3: content check (2026-12-07)

`sutradhar-build audit` measures the tables over every row and writes `audit_report.json`.

Structure (all rows): no duplicate film or person keys; no credit for a film or person that is missing; no person twice in one film's cast; no link from a film to itself; no wiki markup in any plot, lead, name or character; no film without a title.

Agreement between sources (all rows where both sources speak):

| Measure | Films or rows compared | Agree |
|---|---|---|
| Release year, Wikidata vs infobox | 22,727 | 95.6% same, 98.6% within a year |
| Release year, infobox vs IMDb | 25,645 | 96.2% same, 98.9% within a year |
| Director, Wikipedia vs IMDb: at least one shared credit | 25,160 | 96.3% (was 90.8% before this check) |
| Director, Wikipedia vs Wikidata | 19,538 | 97.3% |
| IMDb's first three billed actors found on a Wikipedia cast credit | 75,049 | 89.2% (was 87.6%) |
| Remake source not later than the remake | 2,731 | 97.4% |

What the disagreement is, from reading samples:

- **Directors (45 of the 933 films that do not meet):** about a third are real differences between the sources, a third are duos or "brothers" that one source credits as one name and the other as two people, and a third are one person still held as two (spellings too far apart). That puts missed director merges near 1% of films.
- **Lead actors:** 8,133 IMDb leads have no Wikipedia credit. For 1,441 a name that might be the same person exists among the film's other credits; in a sample of 50 about 30 were the same person. That puts missed merges near 1.2% of lead actors; the rest are actors the Wikipedia cast does not list.
- **Joins made on a similar name (220 read):** 160 drawn across the three rules, 1 or 2 doubtful; 60 drawn from the weakest 8% (no similar spelling, neither name inside the other), 4 or 5 doubtful before two rules were tightened. Estimated wrong joins: about 1 to 1.5% of the 21,586.
- **Remake links (50 read):** 48 right. One wrong kind ("inspired A, which was remade as B") is now read correctly and removed 18 links; the other is a link that leads to a different film of the same name.
- **Dubbed titles (40 read):** all 40 the right film; 2 with one of several languages.

What the check changed: cast lines written as `<small>as</small>`, "As", "Actor: Role", "Role: [[Actor]]", with a trailing "(cameo)", or naming several actors on one line are now read (1,046 names had held the role as well); the identity rules above. 178 cast names (0.04%) still hold a bracket, a colon or a role, from cast lines in rare shapes such as "Sanjay Dutt (Hindi) / Srihari" for two language versions.

These figures are estimates from samples of 40 to 220 read by the builder, not by a second person, and a sample of 50 with 2 errors is consistent with a true error rate anywhere from about 1% to 13%.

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

- `on_source_list` is now a column of `movie`; the 8,468 Wikidata-seed films on no list have it false, so the gold dataset can include or exclude them. Still open: a film linked from a list row counts as Indian because the list says so, which replaces the country guess in `is_indian_list_film()` for row entries (films only mentioned in notes or prose still need the country check).

- Phase 4: decide whether title-only films join `movie`; drop or keep `similar_name` joins and `year_conflict` links; set a minimum plot length.
- `is_indian_list_film()` in `src/sutradhar/lists.py` treats a listed film with no country on Wikidata as Indian; review alongside `is_indian_film()`.

- `is_indian_film()` inclusion rule: co-productions and film kinds (owner: you).
- Indian GPU provider and base model: decided in Phase 6.
