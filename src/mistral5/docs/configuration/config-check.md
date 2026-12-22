# `xolotl config check`

`xolotl config check FILE` reads a `--config` file the way `xolotl serve --config FILE` does and names every setting the server would
refuse, without starting the server, loading a model or touching a GPU. It uses the server's own reader (`serve/config.py`), so
what it accepts is what the server accepts.

```sh
bin/xolotl config check xolotl_config.json [--json] [--python PY]
```

The exit code is 0 when the file is fine, 1 when it has errors and 2 when it could not be checked (no Python, no such command line).

Each error is one line on standard error, `FILE: PLACE: MESSAGE`. With `--json` one object is written to standard output instead:

```json
{
  "file": "/path/xolotl_config.json",
  "ok": false,
  "errors": [
    {"path": "server.bogus", "message": "not a server option (engine flags go under \"engine\")"},
    {"path": "engine", "message": "--nonesuch is not an engine flag"}
  ]
}
```

`path` says what the error is about: `server.KEY`, `engine.KEY`, `models[N]` or `models[N].KEY` for a place in the file, `engine` or
`models[N]` for an engine flag this binary does not have, `--FLAG` for a value the option's own parser refused (`--port`), and
`null` for the file as a whole (it cannot be read, it is not JSON, it is not a v2 config).

## What it checks

- The structure: the file reads, it is a v2 config, `server` and `engine` are objects and `models` lists at least one `{"model": FILE}`.
- Every key under `server`, `engine` and in a model entry: a key in the wrong section, a key that is not a server option, a value of the
  wrong kind. Every such error in the file is listed, not only the first.
- The values, as the command-line parser reads them. This runs only when the keys above are all right.
- The engine flags under `engine` and in the model entries against the flags this binary lists (`--list-flags`).

What only a start finds out is not checked: that the model files exist, that the port is free, which GPUs are there.
`xolotl doctor --config FILE` checks those.
