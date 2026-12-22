"""Run independent engine probes at once."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor


def parallel_map(fn, items: list) -> list:
    """[fn(x) for x in items], run on at most as many threads as there are CPUs; the results keep the order of `items`,
    and the first exception (in that order) is raised once all have finished."""
    if len(items) < 2:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=min(len(items), os.cpu_count() or 1)) as pool:
        return list(pool.map(fn, items))
