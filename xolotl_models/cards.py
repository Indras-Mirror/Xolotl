"""Which card runs a model: the one place that decides it, for the fit list (catalog.evaluate) and for the launch (tune).

Nothing here knows a card by name.  A card counts by its memory and by its CUDA capability (8.6 = RTX 30, 8.9 = RTX 40, 12.0 =
RTX 50), so a card nobody here has ever seen is placed by the same rules:

  main card    has the capability its engine is built for and the memory the variant needs (needs.vram_gb)
  helper card  any second card the engine can use with HELPER_FREE_GB free; it holds experts for the main card

Two sets of tuning numbers exist in the catalogue, "24" (a main card of 20 GB and up) and "12" (a smaller one), and "24+12" = a
big main card with any helper.  They choose settings, they do not lock a card out.

TESTED lists what somebody has run and written down (docs/); a card outside it gets "not tested yet" beside its verdict.
"""
from __future__ import annotations

from . import hw as hwmod

MIN_CAP = (7, 5)             # RTX 20 and newer: what CMake builds without the experimental switch (docs/OLDER_GPUS.md)
HELPER_FREE_GB = 6.0         # a second card with less free holds too few experts to be worth it
SIZE_SLACK = 1.03            # an "8 GB" card reports 7.996

# engines built for other cards than "RTX 20 and newer, any mix": what the main card may be, and which helpers its build has kernels for
ENGINE_CARDS = {
    "ada": {"main": ("8.9", "12.0", "8.6"), "label": "an RTX 30, RTX 40 or RTX 50 card",
            "helper": {"8.6": ("8.0", "8.6", "8.9"), "8.9": ("8.0", "8.6", "8.9"), "12.0": ("8.0", "8.6", "8.9", "12.0")},
            "helper_label": {"8.6": "an RTX 30 or 40", "8.9": "an RTX 30 or 40", "12.0": "an RTX 30, 40 or 50"}},
}
TESTED = {
    "ds41": ("8.6", "8.9", "12.0"), "strata": ("8.6", "8.9", "12.0"), "inkling": ("8.6", "8.9"), "dense": ("8.9",), "glimmer": ("8.9",),
    "lfm3": ("8.9",), "hy4": ("8.9",), "ernie": ("8.9",), "ada": ("8.6", "8.9", "12.0"),
}


class NoCards(Exception):
    """No card (or not enough RAM) for this model; str() is the reason, starting with "no: "."""


def class_needs(variant: dict, cls: str | None) -> dict:
    """The variant's needs on one hardware class: ``needs`` overlaid with ``needs_by_class[cls]``.

    ``needs`` is the 24 GB class (or only) requirement; a 12 GB class run with the experts or K/V in RAM can need
    less VRAM and a different amount of RAM, so it carries its own entry."""
    out = dict(variant.get("needs") or {})
    if cls:
        out.update((variant.get("needs_by_class") or {}).get(cls) or {})
    return out


def _cap(card: dict) -> tuple[int, int] | None:
    c = hwmod.compute_cap(card)
    try:
        major, minor = str(c).split(".")[:2]
        return int(major), int(minor)
    except (ValueError, AttributeError):
        return None


def main_ok(engine: str, card: dict) -> bool:
    """Can this engine be built for the card as its main card?  A card that does not say its capability counts as able, except
    for an engine with a list of its own."""
    own = ENGINE_CARDS.get(engine)
    if own:
        return hwmod.compute_cap(card) in own["main"]
    cap = _cap(card)
    return cap is None or cap >= MIN_CAP


def main_label(engine: str) -> str:
    return (ENGINE_CARDS.get(engine) or {}).get("label") or "an RTX 20 or newer NVIDIA card"


def helper_ok(engine: str, main: dict, card: dict) -> bool:
    own = ENGINE_CARDS.get(engine)
    if own:
        return hwmod.compute_cap(card) in own["helper"].get(hwmod.compute_cap(main) or "", ())
    return main_ok(engine, card)


def helper_label(engine: str, main: dict) -> str:
    own = ENGINE_CARDS.get(engine) or {}
    return (own.get("helper_label") or {}).get(hwmod.compute_cap(main) or "") or "an RTX 20 or newer"


def tested(engine: str, card: dict) -> bool:
    return hwmod.compute_cap(card) in TESTED.get(engine, ())


def main_arch(engine: str, caps: list[str]) -> str | None:
    """For an engine that is built for one main card kind: the CUDA architecture ("89") for these cards, a tested kind first.
    None for the others (built for every card in the PC)."""
    own = ENGINE_CARDS.get(engine)
    if not own:
        return None
    caps = [c if "." in c else c[:-1] + "." + c[-1] for c in map(str, caps)]
    for c in sorted(own["main"], key=lambda c: c not in TESTED.get(engine, ())):
        if c in caps:
            return c.replace(".", "")
    return own["main"][0].replace(".", "")


def _num(x) -> str:
    return "?" if x is None else f"{x:g}"


def _free(card: dict) -> float:
    v = card.get("vram_free_gb")
    return float(v if v is not None else card.get("vram_total_gb") or 0)


def _names(cards: list[dict]) -> str:
    return ", ".join(f"{c.get('name')} {_num(c.get('vram_total_gb'))} GB" for c in cards)


def find_helper(engine: str, main: dict, cards: list[dict], min_gb: float) -> dict | None:
    """The second card with the most free memory that this engine can use beside `main`."""
    able = [c for c in cards if c is not main and helper_ok(engine, main, c)
            and float(c.get("vram_total_gb") or 0) * SIZE_SLACK >= min_gb and _free(c) >= min(min_gb, HELPER_FREE_GB)]
    return max(able, key=_free) if able else None


def pick(model: dict, variant: dict, hw: dict, card: int | None = None, dual: bool = False) -> dict:
    """{"class", "main", "helper", "needs"} for this variant on this machine, or NoCards with the reason.

    card = an nvidia-smi index the person chose as the main card (then a helper only with dual=True)."""
    engine, name = str(model.get("engine")), model.get("name", model.get("id"))
    gpus = sorted(hw.get("gpus") or [], key=lambda c: c.get("index", 0))
    if not gpus:
        raise NoCards(f"no: {name} needs an NVIDIA card (no GPU found)" if not hw.get("other_gpus") else f"no: {name} needs an NVIDIA card "
                      f"(found {', '.join(g['name'] for g in hw['other_gpus'])})")
    if card is not None:
        chosen = [c for c in gpus if c.get("index") == int(card)]
        if not chosen:
            raise NoCards(f"no: card {card} not found (cards: {[c.get('index') for c in gpus]})")
        if not main_ok(engine, chosen[0]):
            raise NoCards(f"no: card {card} ({chosen[0].get('name')}) cannot be the main card: {name} needs {main_label(engine)}")
    mains = [c for c in (chosen if card is not None else gpus) if main_ok(engine, c)]
    if not mains:
        raise NoCards(f"no: {name} needs {main_label(engine)} as the main card (found {_names(gpus)})")

    ram = hw.get("ram_total_gb")
    options, small, short = [], [], []
    for m in mains:
        total = float(m.get("vram_total_gb") or 0)
        cls = "24" if total >= hwmod.CARD_24_GB else "12"
        want = float(class_needs(variant, "24+12").get("helper_vram_gb") or 0) if cls == "24" else 0.0
        helper = find_helper(engine, m, gpus, want) if want and (card is None or dual) else None
        if card is not None and dual and want and helper is None:
            raise NoCards(f"no: no second card with {_num(want)} GB+ for the expert tier")
        if helper is not None:
            cls = "24+12"
        needs = class_needs(variant, cls)
        need = max(float(needs.get("vram_gb") or 0), float(needs.get("min_card_gb") or 0))
        less = needs.get("small_card") or {}          # what still works, with its own note, on a card below that
        if total * SIZE_SLACK < need and less:
            needs = {**needs, **less}
            need = float(less["vram_gb"])
        if total * SIZE_SLACK < need:
            small.append(need)
        elif ram is not None and ram < float(needs.get("ram_gb") or 0):
            short.append(float(needs["ram_gb"]))
        else:
            # the freest card (in steps of 4 GB, so a desktop on one of two equal cards does not decide), then a tested kind, then the newer.
            # An engine built for one kind of main card must get the same answer at every start, and the one main_arch builds for:
            # a card of 20 GB and up before a smaller one, the first kind of its list, then the memory
            key = (total >= hwmod.CARD_24_GB, -ENGINE_CARDS[engine]["main"].index(hwmod.compute_cap(m)), total) if engine in ENGINE_CARDS else (round(_free(m) / 4), tested(engine, m), _cap(m) or (0, 0), _free(m))
            options.append((key,
                            {"class": cls, "main": m, "helper": helper, "needs": needs}))
    if options:
        return max(options, key=lambda o: o[0])[1]
    if short:
        raise NoCards(f"no: {name} needs ~{_num(min(short))} GB RAM (this machine has {_num(ram)} GB)")
    hint = (model.get("tuning") or {}).get("no_fit_hint")
    raise NoCards(f"no: {name} needs a {_num(min(small))} GB+ card (found {_names(mains)})" + (f" - {hint}" if hint else ""))
