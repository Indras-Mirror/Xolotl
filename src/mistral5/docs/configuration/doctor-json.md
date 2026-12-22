# `xolotl doctor --json`

`xolotl doctor --json` runs the same checks as `xolotl doctor`, with the same verdicts, and writes one JSON object to standard output instead of lines to
standard error. A script or tool can read the machine and the checks from it. The exit code is the same as without `--json`: 0
when no check failed, 1 when one did. Nothing else is written to standard output.

```sh
bin/xolotl doctor --json [--config FILE | MODEL.xolotl] [--models-dir DIR] [--python PY] [server args...]
```

`--models-dir DIR` names the folder the models are (or will be) kept in, so the free disk space can be reported before a model
exists. With a model file in the settings, its own folder is the one reported; `--models-dir` takes its place when both are given.

## The object

```json
{
  "schema": 1,
  "ok": true,
  "python": {"version": "3.12.4", "executable": "/path/to/python"},
  "driver": {"name": "610.57.04", "cuda": "13.3"},
  "gpus": [{"index": 0, "name": "RTX 5090", "arch": "12.0", "vram_mib": 32607}],
  "cuda": {"cublas": {"found": true, "path": "/usr/local/cuda/lib64/libcublas.so.13", "version": "13.6.0"}},
  "ram": {"total_mib": 124113, "available_mib": 89553},
  "disk": {"path": "/data/models", "free_bytes": 227761209344, "total_bytes": 488420507648},
  "checks": [{"id": "driver", "status": "ok", "message": "the NVIDIA driver 610.57.04 (CUDA 13.3)"}]
}
```

- `schema` is the version of this format. `ok` is true when no check has the status `fail`.
- A value the machine does not give is `null`: `vram_mib` of a card the driver library does not describe, `driver` and
  `gpus` when the checks skip the machine (`--mock-engine`), `disk` when no folder is known.
- `gpus` lists the cards the process sees (`CUDA_VISIBLE_DEVICES` applies); `index` is the `nvidia-smi` number and `arch` the
  compute capability.
- `ram.available_mib` is the RAM the process can get, capped by a container's limit on Linux.
- `checks` has one entry per check, in order. `status` is `ok`, `warn` or `fail`, and `message` is the line `xolotl doctor`
  prints (a `warn` as a `warning:` line), with its fix when the status is `fail`.

## Checks

| id | What it looks at | `warn` |
| --- | --- | --- |
| `driver` | the NVIDIA driver is present and of a CUDA 13 release | never |
| `gpu` | a Blackwell card of this build's compute capability is visible | never |
| `cublas` | the cuBLAS library loads | never |
| `ram` | the RAM the process can get | less than 8 GiB available |
| `wsl` | running under WSL2 | always on WSL2 (omitted elsewhere) |
| `python` | the interpreter and the packages `uv.lock` pins | never |
| `config`, `model`, `port` | the config file reads, the model files exist, the server's port is free or held by a running Xolotl server | never |
| `web_port` | the separate web listener is configured correctly and its port is free | never |
| `disk` | free space where the models are | less than 10 GiB free |
| `arguments` | the command line could be read | never |

Only `fail` stops `xolotl serve`. A check that cannot run because an earlier one failed (the settings, when Python is not set up)
is left out.
