#!/usr/bin/env python3
"""check-readme-knobs.py — README env-knob tables must not drift from
docs/configuration.md (the duplicated tables caused two flipped defaults
to ship in Dec 2026: COLI_IO_DEVICE_SCHED and COLI_PREFETCH_STALE_DROP
documented "off" while the code defaults them on).

For every `COLI_*` knob rowed in BOTH files: the knob must exist in
configuration.md, and the Default cells must agree after normalization
(backticks/bold stripped, whitespace collapsed, case folded, trailing
parenthetical notes dropped). README-only or config-only knobs are fine
(README is a curated subset) — disagreement is not.

Usage: python3 scripts/check-readme-knobs.py [--list]
Exit 1 on any name/default mismatch.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def parse_table(path: Path) -> dict:
    """`COLI_X` -> normalized default cell, from markdown table rows whose
    header has a Default column (configuration.md also has a
    Knob|What-moves table whose second column is prose, not a default)."""
    out = {}
    row = re.compile(r"^\|\s*\[?`?(COLI_[A-Z0-9_]+)`?\]?(?:\([^)]*\))?[^|]*\|\s*([^|]*)\|")
    header = re.compile(r"^\|([^|]*)\|([^|]*)\|")
    section = re.compile(r"^###\s+`(COLI_[A-Z0-9_]+)`")
    default_line = re.compile(r"^\*\*Default:\*\*\s*(.+?)\.?\s*$")
    in_default_table = False
    current_section = None
    for line in path.read_text().splitlines():
        sm = section.match(line)
        if sm:
            current_section = sm.group(1)
            continue
        dm = default_line.match(line)
        if dm and current_section is not None:
            out.setdefault(current_section, normalize(dm.group(1)))
            current_section = None
            continue
        hm = header.match(line)
        if hm and ("var" in hm.group(1).lower() or "knob" in hm.group(1).lower()):
            in_default_table = "default" in hm.group(2).lower()
            continue
        if not in_default_table:
            continue
        m = row.match(line)
        if not m:
            continue
        name, default = m.group(1), m.group(2)
        if name.endswith("_"):
            continue  # wildcard row (COLI_CUDA_*), not a knob
        out.setdefault(name, normalize(default))
    return out


def normalize(cell: str) -> str:
    cell = cell.replace("`", "").replace("*", "")
    # Combined README rows (`COLI_X` / `_SUFFIX` | on / 1): the first
    # segment is this knob's default; configuration.md rows them separately.
    cell = cell.split(" / ")[0]
    cell = re.sub(r"\s*\([^)]*\)\s*$", "", cell.strip())
    cell = re.sub(r"\s+", " ", cell).strip().lower()
    cell = cell.replace(" %", "%")
    # `0` = off spellings and friends
    cell = cell.replace(" = off", "").replace(" (off)", " off")
    return cell


def main() -> int:
    readme = parse_table(ROOT / "README.md")
    config = parse_table(ROOT / "docs" / "configuration.md")
    problems = []
    for name in sorted(readme):
        if name not in config:
            problems.append(f"{name}: in README but missing from docs/configuration.md")
            continue
        if readme[name] != config[name]:
            problems.append(
                f"{name}: default drift — README {readme[name]!r} vs configuration.md {config[name]!r}"
            )
    if "--list" in sys.argv:
        for name in sorted(readme):
            print(name, readme[name], "<->", config.get(name, "<missing>"))
    if problems:
        print("README knob drift (docs/configuration.md is canonical):")
        for p in problems:
            print(f"  {p}")
        return 1
    print(f"README knobs consistent ({len(readme)} checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
