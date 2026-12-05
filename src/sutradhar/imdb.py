"""Phase 2c: download IMDb's official non-commercial TSV files.

Files are stored untouched under ``data/raw/imdb/<run>/``. They are licensed
for personal, non-commercial use only and must not be redistributed.
Downloads resume from a ``.part`` file if interrupted.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import requests

from sutradhar import config
from sutradhar.http import FetchError, retry_delay

log = logging.getLogger(__name__)

CHUNK_BYTES = 1 << 20
MAX_ATTEMPTS = 4
TIMEOUT = (30, 120)  # connect, read


def download(url: str, target: Path) -> dict:
    """Download ``url`` to ``target``, resuming a partial file when possible."""
    part = target.with_name(target.name + ".part")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = None
        already = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": config.USER_AGENT}
        if already:
            headers["Range"] = f"bytes={already}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=TIMEOUT) as response:
                if response.status_code == 416:      # .part already holds the whole file
                    part.unlink()
                    continue
                if response.status_code not in (200, 206):
                    raise FetchError(f"{url}: HTTP {response.status_code}")
                resumed = response.status_code == 206
                expected = int(response.headers["Content-Length"]) + (already if resumed else 0)
                with open(part, "ab" if resumed else "wb") as handle:
                    for chunk in response.iter_content(CHUNK_BYTES):
                        handle.write(chunk)
                last_modified = response.headers.get("Last-Modified")
            actual = part.stat().st_size
            if actual != expected:
                raise FetchError(f"{url}: got {actual} bytes, expected {expected}")
            part.replace(target)
            return {"file": target.name, "bytes": actual, "last_modified": last_modified,
                    "sha256": _sha256(target)}
        except (requests.RequestException, FetchError) as exc:
            if attempt == MAX_ATTEMPTS:
                raise FetchError(f"download failed after {MAX_ATTEMPTS} attempts: {exc}") from exc
            delay = retry_delay(response, attempt)
            log.warning("download %s attempt %d failed (%s); retrying in %.0fs",
                        target.name, attempt, exc, delay)
            time.sleep(delay)
    raise FetchError(f"download of {url} did not complete")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def ingest(run_id: str) -> dict:
    out_dir = config.RAW_IMDB_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = out_dir / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else {}
    for file_name in config.IMDB_FILES:
        target = out_dir / file_name
        if target.exists() and file_name in manifest:
            log.info("imdb: already have %s", file_name)
            continue
        log.info("imdb: downloading %s", file_name)
        manifest[file_name] = download(config.IMDB_BASE_URL + file_name, target)
        manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
