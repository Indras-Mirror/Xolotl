"""Launcher (wrapper) maker for Xolotl models: `xol-<model id>` scripts and optional systemd user units.

    from xolotl_models import wrap
    path = wrap.write_launcher("lfm3")                 # ~/.local/bin/xol-lfm3 (POSIX sh)
    path = wrap.write_launcher("lfm3", bin_dir="/tmp/bin")
    unit = wrap.write_systemd_unit("lfm3")             # ~/.config/systemd/user/xolotl-lfm3.service
    print(wrap.systemd_commands("lfm3"))               # enable/start commands (printed, never run)

Every launcher carries a marker comment (`xolotl-launcher`).  An existing file without the marker was not written by
xolotl and is never overwritten unless `force=True` or an `ask(path)` callback returns True.

POSIX launcher:  `exec xolotl run <id> "$@"`  (~/.local/bin/xol-<id>, mode 0755)
Windows launcher: `xol-<id>.cmd` under %LOCALAPPDATA%\\Xolotl\\bin calling `xolotl.cmd run <id> %*`
"""
from __future__ import annotations

import os
from pathlib import Path

MARKER = "xolotl-launcher"
LAUNCHER_MARKER = f"# {MARKER}"          # POSIX comment form (also matched inside .cmd's `rem` line)
SYSTEMD_MARKER = f"# {MARKER}"
UNIX_BIN = Path.home() / ".local" / "bin"


class LauncherError(RuntimeError):
    """Refused to overwrite a file that xolotl did not create (or an unsupported host OS)."""


def os_name() -> str:
    if os.name == "nt":
        return "windows"
    return "linux"


def launcher_name(model_id: str, os_name_: str | None = None) -> str:
    """`xol-<id>` on POSIX, `xol-<id>.cmd` on Windows."""
    name = f"xol-{model_id}"
    if (os_name_ or os_name()) == "windows":
        return name + ".cmd"
    return name


def default_bin_dir(env: dict | None = None, os_name_: str | None = None) -> Path:
    """Where launchers go: $XOLOTL_BIN_DIR, else ~/.local/bin (Linux) or %LOCALAPPDATA%\\Xolotl\\bin (Windows)."""
    env = os.environ if env is None else env
    if env.get("XOLOTL_BIN_DIR"):
        return Path(env["XOLOTL_BIN_DIR"]).expanduser()
    if (os_name_ or os_name()) == "windows":
        base = env.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Xolotl" / "bin"
    return Path(env.get("HOME") or str(Path.home())).expanduser() / ".local" / "bin"


def default_systemd_dir(env: dict | None = None) -> Path:
    env = os.environ if env is None else env
    if env.get("XOLOTL_SYSTEMD_DIR"):
        return Path(env["XOLOTL_SYSTEMD_DIR"]).expanduser()
    base = env.get("XDG_CONFIG_HOME") or str(Path(env.get("HOME") or str(Path.home())).expanduser() / ".config")
    return Path(base) / "systemd" / "user"


def launcher_text(model_id: str, os_name_: str | None = None) -> str:
    """The launcher script body.  Self-tunes on every start because it just calls `xolotl run <id>`."""
    if (os_name_ or os_name()) == "windows":
        return (
            "@echo off\r\n"
            f"rem {MARKER}: managed by xolotl (written by `xolotl wrap`)\r\n"
            f'xolotl.cmd run {model_id} %*\r\n'
        )
    return (
        "#!/bin/sh\n"
        f"# {MARKER}: managed by xolotl (written by `xolotl wrap`)\n"
        f'exec xolotl run {model_id} "$@"\n'
    )


def is_ours(path: str | os.PathLike) -> bool:
    """True when the file exists and carries the xolotl launcher marker."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return MARKER in text


def write_launcher(model_id: str, path: str | os.PathLike | None = None, *, bin_dir=None, force: bool = False,
                   ask=None, os_name_: str | None = None) -> Path:
    """Write `xol-<id>` (or `.cmd` on Windows) and return its Path.

    Never overwrites a file without the xolotl marker unless `force=True` or `ask(path)` returns True; raises
    LauncherError otherwise."""
    osn = os_name_ or os_name()
    if path is None:
        base = Path(bin_dir) if bin_dir is not None else default_bin_dir(os_name_=osn)
        path = base / launcher_name(model_id, osn)
    p = Path(path)
    if p.exists() or p.is_symlink():
        if not is_ours(p):
            if force:
                pass
            elif ask is not None and ask(p):
                pass
            else:
                raise LauncherError(
                    f"{p} exists and was not written by xolotl (no {MARKER} marker); pass --force to overwrite it")
    p.parent.mkdir(parents=True, exist_ok=True)
    body = launcher_text(model_id, osn)
    if osn == "windows":
        # write bytes so the CRLF line endings survive on every host
        p.write_bytes(body.encode("utf-8"))
    else:
        p.write_text(body, encoding="utf-8", newline="\n")
        try:
            p.chmod(0o755)
        except OSError:
            pass
    return p


def systemd_unit_name(model_id: str) -> str:
    return f"xolotl-{model_id}.service"


def systemd_unit_text(model_id: str, description: str | None = None) -> str:
    """A user systemd unit: runs the launcher, restarts on failure.  Never enabled by xolotl itself."""
    desc = description or f"Xolotl model server: {model_id}"
    return (
        f"{SYSTEMD_MARKER}: managed by xolotl (written by `xolotl wrap --systemd`)\n"
        "[Unit]\n"
        f"Description={desc}\n"
        "After=network-online.target\n"
        "\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart=xol-{model_id}\n"
        "Restart=on-failure\n"
        "RestartSec=5\n"
        "\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def write_systemd_unit(model_id: str, unit_dir: str | os.PathLike | None = None, *, description: str | None = None,
                       force: bool = False, ask=None) -> Path:
    """Write `xolotl-<id>.service` into the user's systemd unit directory (or `unit_dir`).  Returns its Path.

    Same no-overwrite rule as write_launcher: a foreign file is refused unless `force=True` or `ask(path)` is True."""
    base = Path(unit_dir) if unit_dir is not None else default_systemd_dir()
    p = base / systemd_unit_name(model_id)
    if p.exists() or p.is_symlink():
        if not is_ours(p):
            if force:
                pass
            elif ask is not None and ask(p):
                pass
            else:
                raise LauncherError(
                    f"{p} exists and was not written by xolotl (no {MARKER} marker); pass --force to overwrite it")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(systemd_unit_text(model_id, description), encoding="utf-8", newline="\n")
    return p


def systemd_commands(model_id: str) -> str:
    unit = systemd_unit_name(model_id)
    return ("systemctl --user daemon-reload\n"
            f"systemctl --user enable --now {unit}\n"
            f"# stop it: systemctl --user stop {unit}")


def remove_launcher(model_id: str, *, bin_dir=None, os_name_: str | None = None) -> bool:
    """Remove a launcher only if xolotl wrote it.  Returns True when something was removed."""
    osn = os_name_ or os_name()
    base = Path(bin_dir) if bin_dir is not None else default_bin_dir(os_name_=osn)
    p = base / launcher_name(model_id, osn)
    if p.exists() and is_ours(p):
        p.unlink()
        return True
    return False
