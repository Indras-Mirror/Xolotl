#!/usr/bin/env python3
"""Cut a .basalt pack into parts, or join its parts, without reconverting. Parts are NAME-01.basalt, NAME-02.basalt, ...
(a pack that fits one file is NAME.basalt); a section is never split across files, and every section arrives byte for
byte.

  resplit.py PACK --out DIR [--max-part-gb 480]    write the parts (or the one file) of PACK into the new files in DIR
  resplit.py PACK --in-place [--max-part-gb 480]   cut a one-file PACK where it lies: the later parts move out of the
                                                   file's tail chunk by chunk, each chunk verified before the file is
                                                   shortened, so no second copy of the pack is needed. After an
                                                   interruption run the same command again.

PACK is a one-file pack or part 1 of a pack of parts. A size is in GB of 10^9 bytes (what Hugging Face counts).
The result is read back against every section's hash (--no-verify skips it).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_file as M  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", help="a .basalt file, or part 1 (NAME-01.basalt) of one")
    ap.add_argument("--out", metavar="DIR", help="a folder for the new files (they must not exist)")
    ap.add_argument("--in-place", action="store_true", help="split a one-file pack where it lies")
    ap.add_argument("--max-part-gb", type=float, default=480, metavar="GB", help="largest part, in GB (default 480)")
    ap.add_argument("--no-verify", action="store_true", help="skip reading the result back against the hashes")
    a = ap.parse_args(argv)
    if a.in_place == (a.out is not None):
        ap.error("give --out DIR or --in-place")
    limit = int(a.max_part_gb * 1e9)
    try:
        files = M.split_in_place(a.pack, limit) if a.in_place else M.resplit(a.pack, a.out, limit)
        for f in files:
            print(f"{f}  {Path(f).stat().st_size} bytes")
        if not a.no_verify:
            bad = M.verify_all(files[0])
            if bad:
                print("sections that do not match their hash: " + ", ".join(bad), file=sys.stderr)
                return 1
            print("every section matches its hash")
    except (ValueError, OSError) as e:
        print(f"resplit: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
