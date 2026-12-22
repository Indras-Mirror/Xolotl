"""pointer_server.py - serves the pointer model on ws://127.0.0.1:8765/ws for any Dexter-1 client (cu sky --motor, Dexter's own client, Freefall).

The session and wire code is Steelman Labs' own (github.com/Steelman-Labs/dexter, Apache-2.0), imported from a checkout (--dexter <repo>/src);
only the model behind it is replaced: pointer_model.py on xolotl-pointer + strata-vision.  Needs numpy, pillow, websockets, msgpack, tokenizers,
safetensors; no torch.  This machine only: the address is not an option."""
import argparse, asyncio, logging, os, sys, types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pointer_model as pm          # first: it sets numpy's thread count
import numpy as np


def stand_in(name, **have):
    """An import of theirs that would load torch, replaced by the few names the session code reads."""
    m = types.ModuleType(name); m.__dict__.update(have); sys.modules[name] = m; return m


@dataclass(frozen=True)
class ServerConfig:
    n_history_cursor_states: int = pm.HISTORY
    input_frame_stride_ms: int = pm.STRIDE_MS
    chunk_size: int = pm.ROWS
    history_stride: int = 1
    action_offset: int = pm.OFFSET
    control_hz: int = pm.HZ
    action_dim: int = 5
    click_hold_ms: int = pm.HOLD_MS


@dataclass(frozen=True)
class Fire:
    jpegs: list
    states: list
    times: list
    instruction_start: float
    task: str


@dataclass(frozen=True)
class FireResult:
    actions: np.ndarray
    pointer_xy: tuple
    task_status: tuple


class Runner:
    """What a Connection asks of a model: `checkpoint`, `served` and fire()."""
    def __init__(self, model, sizes, spec, served, native_grid):
        self.model, self.checkpoint = model, ServerConfig(); self.pool = ThreadPoolExecutor(1)
        self.served = served(spec, tuple(sorted({native_grid(s.width, s.height, spec) for s in sizes})))

    async def fire(self, fire):
        return await asyncio.get_running_loop().run_in_executor(self.pool, self.run, fire)

    def run(self, f):
        a, xy, status = self.model.step(f.jpegs, f.states, f.times, f.task)
        if not np.isfinite(a).all(): raise ValueError("the model returned a non-finite step")
        logging.getLogger("pointer").debug("%s -> %s gesture %d status %s %s", f.task[-60:], xy, self.model.gesture, status, self.model.ms)
        return FireResult(a, xy, status)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a = p.add_argument
    a("--model", required=True, help="folder with the GGUF, the mmproj, heads.safetensors, tokenizer.json, model_settings.json"); a("--engine", required=True, help="xolotl-pointer"); a("--vision", required=True, help="strata-vision")
    a("--dexter", required=True, help="the src folder of a Steelman-Labs/dexter checkout"); a("--port", type=int, default=8765); a("--idle-stop-min", type=float, default=15.0); a("--keep-running", action="store_true"); a("--vision-cpu", action="store_true"); a("--debug", action="store_true"); o = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if o.debug else logging.INFO, stream=sys.stderr, format="%(asctime)s %(levelname)s %(name)s %(message)s"); logging.getLogger("websockets").setLevel(logging.WARNING); logging.getLogger("PIL").setLevel(logging.WARNING)
    sys.path[:0] = [os.path.join(o.dexter, d) for d in ("server", "interfaces")]
    stand_in("torch", Tensor=object, device=object); stand_in("torchvision"); stand_in("torchvision.transforms", InterpolationMode=object); stand_in("torchvision.transforms.v2", functional=None)
    for n in ("transformers", "transformers.models", "transformers.models.qwen2_vl"): stand_in(n)
    stand_in("transformers.models.qwen2_vl.image_processing_qwen2_vl", smart_resize=pm.smart_resize)
    stand_in("dexter_model.inference", PREPROCESSOR_FILENAME=""); stand_in("dexter_model.prefix", Segment=IntEnum("Segment", {"TEXT": 0, "STATE": 1, "FOVEA": 2, "HEAD": 4, "FRAME": 5}))
    stand_in("dexter_server.runner", Fire=Fire, FireResult=FireResult, Runner=Runner, ServerConfig=ServerConfig, ModelRunner=Runner, ModelDirError=RuntimeError, download_model_dir=None)
    from dexter_model.episode import GridSpec, ServedGrids, native_grid
    from dexter_server.config import CAPTURE_SIZES
    from dexter_server.model_settings import load_model_settings
    from dexter_server.server import read_key, serve_until_stopped
    model = pm.PointerModel(o.model, o.engine, o.vision, gpu=not o.vision_cpu); runner = Runner(model, CAPTURE_SIZES, GridSpec(pm.FACTOR, pm.MIN_PX, pm.MAX_PX), ServedGrids, native_grid)
    try: asyncio.run(serve_until_stopped(runner, load_model_settings(Path(o.model) / "model_settings.json"), read_key(), "127.0.0.1", o.port, None if o.keep_running else o.idle_stop_min * 60))
    finally: model.close()


if __name__ == "__main__":
    main()
