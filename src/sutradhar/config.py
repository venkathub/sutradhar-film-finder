"""Project-wide constants: paths, endpoints and Wikidata identifiers."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_WIKIDATA_DIR = DATA_DIR / "raw" / "wikidata"
RAW_WIKIPEDIA_DIR = DATA_DIR / "raw" / "wikipedia"
RAW_IMDB_DIR = DATA_DIR / "raw" / "imdb"
RAW_WIKIPEDIA_LISTS_DIR = DATA_DIR / "raw" / "wikipedia_lists"
RAW_WIKIPEDIA_LINKS_DIR = DATA_DIR / "raw" / "wikipedia_links"
SEED_DIR = DATA_DIR / "seed"
CLEAN_DIR = DATA_DIR / "clean"

WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"

# IMDb's official non-commercial files (personal use only; no plots).
IMDB_BASE_URL = "https://datasets.imdbws.com/"
IMDB_FILES = [
    "title.ratings.tsv.gz",
    "title.crew.tsv.gz",
    "title.basics.tsv.gz",
    "name.basics.tsv.gz",
    "title.akas.tsv.gz",
    "title.principals.tsv.gz",
]

# Wikimedia asks automated clients to identify themselves. Deliberately generic:
# no personal contact details are sent.
USER_AGENT = "sutradhar-dataset-builder/0.1 (personal learning project)"

# Countries of origin that count as "Indian". The two historic entities cover
# films released before 1950 that Wikidata does not tag with modern India.
INDIAN_COUNTRY_QIDS = {
    "Q668": "India",
    "Q129286": "British Raj",
    "Q1775277": "Dominion of India",
}

FILM_CLASS_QID = "Q11424"  # "film"; every film kind is a subclass of this

# Wikidata properties used by the seed step.
P_INSTANCE_OF = "P31"
P_COUNTRY_OF_ORIGIN = "P495"
P_PUBLICATION_DATE = "P577"
P_ORIGINAL_LANGUAGE = "P364"
P_IMDB_ID = "P345"
P_BASED_ON = "P144"
P_DERIVATIVE_WORK = "P4969"
