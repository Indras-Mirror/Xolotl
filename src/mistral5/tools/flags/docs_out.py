"""The reference tables of docs/configuration: the cells of each flag's row, written from the flag table.

A table of a page is written from the table when the line above its header is the mark, which names the programs its
rows belong to: `<!-- flag rows: server engine -->`. The page keeps what is layout: which flags have a row, their
order, and the first cell (a row may name several flags; its cells are those of the first). The other cells are the
entry's `doc`. A row that names no flag of those programs (a request key, say) is left as it stands.
"""
from __future__ import annotations

import re

from serve.flag_table import facts

PAGES = ("docs/configuration/index.md", "docs/configuration/diagnostics.md")
MARK = re.compile(r"<!-- flag rows: ([a-z ]+) -->")
CELLS = {"Where": "where", "Binary": "binary", "Type, values": "type", "Default": "default", "What it does": "text"}
WHERE = {"server": "server", "entry": "entry or engine", "model-entry": "entry only", "command-line": "command line"}


def row_keys(cell: str) -> list[str]:
    """The table keys a row's first cell names: `max-new`, `--max-new N` and `-t LIST` are max-new, max-new and -t."""
    out = []
    for word in re.findall(r"`([^`]+)`", cell):
        m = re.match(r"--([a-z0-9][a-z0-9-]*)|(-[a-zA-Z])\b|([a-z0-9][a-z0-9-]*)", word)
        if m:
            out.append(m.group(1) or m.group(2) or m.group(3))
    return out


def where_cell(section: str, flag: dict) -> str:
    """Where a setting is given, when the entry's doc does not say: the config file's place for a server option."""
    if section == "server":
        return WHERE[flag.get("scope", "server")]
    return f"entry or engine (`{flag['value']}`)" if flag.get("form") == "optional" else "entry or engine"


def cells_of(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip()[1:-1])]


def row_line(cells: list[str]) -> str:
    return "|" + "|".join(f" {c} " if c else " " for c in cells) + "|"


def written(table: dict, text: str, used: list | None = None) -> str:
    """The page with the rows of its marked tables written from the table. `used` collects (section, key) per row."""
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        mark = MARK.fullmatch(lines[i])
        if not mark or i + 2 >= len(lines) or not lines[i + 1].startswith("|"):
            i += 1
            continue
        sections = mark.group(1).split()
        columns = cells_of(lines[i + 1])
        i += 3   # the mark, the header, the rule
        while i < len(lines) and lines[i].startswith("|"):
            cells = cells_of(lines[i])
            keys = row_keys(cells[0])
            section = next((s for s in sections if keys and all(k in table[s] for k in keys)), None)
            if section is not None:
                entry = table[section][keys[0]]
                doc = entry.get("doc")
                if doc is None:
                    raise ValueError(f"line {i + 1}: {keys[0]} has no doc in [{section}] of data/flags.toml")
                if any(table[section][k].get("doc_in") != keys[0] for k in keys[1:]):
                    raise ValueError(f"line {i + 1}: each flag after {keys[0]} names it with doc_in in data/flags.toml")
                new = [cells[0]]
                for column in columns[1:]:
                    name = CELLS.get(column)
                    if name is None:
                        raise ValueError(f"line {i + 1}: no cell of a flag's doc is called {column!r}")
                    new.append(doc[name] if name in doc else where_cell(section, facts(entry)) if name == "where" else "")
                lines[i] = row_line(new)
                if used is not None:
                    used.append((section, keys[0]))
            i += 1
    return "\n".join(lines)


def outputs(table: dict, root) -> dict[str, str]:
    """{page: its text with the flag rows written}. Every doc of the table has its one row on a page."""
    used: list = []
    out = {page: written(table, (root / page).read_text(encoding="utf-8"), used) for page in PAGES}
    have = {(s, k) for s in table for k, e in table[s].items() if "doc" in e}
    twice = sorted({u for u in used if used.count(u) > 1})
    missing = sorted(have - set(used))
    if twice or missing:
        raise ValueError("; ".join([f"[{s}.{k}] has two rows in docs/configuration" for s, k in twice] +
                                   [f"[{s}.{k}] has a doc and no row in docs/configuration" for s, k in missing]))
    return out
