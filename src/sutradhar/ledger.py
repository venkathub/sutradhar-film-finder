"""Remember which items each numbered download batch covered.

Batch files are named by position (``..._003``), so asking again with a longer
item list would silently reuse files that hold different items. A ledger keeps
every earlier request as a fixed group; anything new becomes a further group
with its own file prefix.
"""

from __future__ import annotations

import json
from pathlib import Path


def groups(ledger_file: Path, items: list[str]) -> list[list[str]]:
    """Return all groups so far, after adding a group for items not yet seen."""
    stored: list[list[str]] = json.loads(ledger_file.read_text(encoding="utf-8")) if ledger_file.exists() else []
    seen = {item for group in stored for item in group}
    new_items = [item for item in items if item not in seen]
    if new_items or not stored:
        stored.append(new_items)
        ledger_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = ledger_file.with_suffix(".tmp")
        tmp_file.write_text(json.dumps(stored), encoding="utf-8")
        tmp_file.replace(ledger_file)
    return stored


def prefix(base: str, group_number: int) -> str:
    """File prefix for a group; the first group keeps the plain name."""
    return base if group_number == 0 else f"{base}g{group_number}"
