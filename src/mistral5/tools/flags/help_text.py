"""The option blocks of a program's --help: `  --flag VALUE   text` with the text's later lines under its first."""
from __future__ import annotations

import re

from serve.flag_table import facts, help_blocks


def filled(text: str, flag: dict) -> str:
    """`text` with {default}, {min} and {max} taken from the entry's facts."""
    def value(m: re.Match) -> str:
        v = flag[m.group(1)]
        return str(v)
    return re.sub(r"\{(default|min|max)\}", value, text)


def block_lines(block: dict, flag: dict, column: int) -> list[str]:
    """One block's lines. The text starts at `column`, or two spaces after a usage that reaches it (`pad` spaces when the
    block says so); a later line that starts `^N ` is indented N instead."""
    usage, lines = block["usage"], filled(block["text"], flag).split("\n")
    pad = block.get("pad", column - 2 - len(usage) if len(usage) <= column - 3 else 2)
    out = ["  " + usage + (" " * pad + lines[0] if lines[0] else "")]
    for line in lines[1:]:
        m = re.match(r"\^(\d+) (.*)$", line)
        out.append(" " * int(m.group(1)) + m.group(2) if m else " " * column + line)
    return out


def option_lines(section: dict, column: int, keep=lambda key, entry: True) -> list[str]:
    """Every help line of a section's entries, in the table's order."""
    out: list[str] = []
    for key, entry in section.items():
        if keep(key, entry):
            for block in help_blocks(key, entry):
                out += block_lines(block, facts(entry), column)
    return out
