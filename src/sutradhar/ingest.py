"""Phase 2 command line: download raw data for a seed run."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import re

from sutradhar import credits, imdb, wikipedia

SOURCES = {
    "credits": credits.ingest,      # Wikidata cast, crew, genre, runtime
    "wikipedia": wikipedia.ingest,  # article wikitext
    "imdb": imdb.ingest,            # official TSV files
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download raw data for the films in a seed run.")
    parser.add_argument("source", choices=[*SOURCES, "all"])
    parser.add_argument("--run", default=dt.date.today().isoformat(),
                        help="seed run id to ingest for (default: today's date)")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run):
        parser.error("--run may contain only letters, digits, '-' and '_'")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    names = list(SOURCES) if args.source == "all" else [args.source]
    for name in names:
        print(json.dumps({name: SOURCES[name](args.run)}, indent=2))


if __name__ == "__main__":
    main()
