#!/usr/bin/env python3
"""Makes an Xolotl Focus file from the state means that capture.py collected.

    python src/ada/tools/focus/fit.py means.bin focus-medium.str --strength 0.28
    XOLOTL_STEER=focus-medium.str xolotl-ada serve MODEL.xolotl ...

For each layer the vector is the mean state of the last thinking tokens before the end of thinking, minus the mean state of all the other
thinking tokens, times the strength. The engine adds it to the layer's attention output.
"""
import argparse
import struct

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("means")
    ap.add_argument("out")
    ap.add_argument("--strength", type=float, default=0.28)
    ap.add_argument("--layers", default="20,22,24,26,28,30", help="the layers that get one (default: every second one from 20 to 30)")
    a = ap.parse_args()

    with open(a.means, "rb") as f:
        if f.read(4) != b"STM1":
            raise SystemExit(f"{a.means}: not a state means file")
        n_embd, n_layers = struct.unpack("<2i", f.read(8))
        n_rest, n_tail = struct.unpack("<2d", f.read(16))
        sums = np.frombuffer(f.read(16 * n_layers * n_embd), "<f8").reshape(2, n_layers, n_embd)
        norms = np.frombuffer(f.read(16 * n_layers), "<f8").reshape(2, n_layers)
    if not n_rest or not n_tail:
        raise SystemExit("no thinking tokens in it")
    layers = {int(x) for x in a.layers.split(",")}
    if not all(0 <= x < n_layers for x in layers):
        raise SystemExit(f"layers are 0 to {n_layers - 1}")

    diff = sums[1] / n_tail - sums[0] / n_rest
    # entry l is the state that enters layer l, so what layer l leaves behind is entry l + 1
    behind = diff[[min(x + 1, n_layers - 1) for x in range(n_layers)]]
    print(f"{n_rest + n_tail:.0f} thinking tokens, {n_tail:.0f} of them right before the end")
    for x in sorted(layers):
        size = np.linalg.norm(norms[0][min(x + 1, n_layers - 1)] / n_rest)
        print(f"layer {x}: the difference is {np.linalg.norm(behind[x]) / size:.1%} of the state's size")
    with open(a.out, "wb") as o:
        o.write(b"STR1" + struct.pack("<2i", n_embd, n_layers))
        for x in range(n_layers):
            o.write(struct.pack("<i", x in layers))
            if x in layers:
                o.write((a.strength * behind[x]).astype("<f4").tobytes())


if __name__ == "__main__":
    main()
