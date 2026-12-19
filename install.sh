#!/bin/sh
# Xolotl installer for Linux x86_64 with an NVIDIA card.
#
#   curl -fsSL https://raw.githubusercontent.com/Indras-Mirror/Xolotl/main/install.sh | sh
#
# What it does: checks the Linux + NVIDIA + git + Python (>= 3.10, venv) prerequisites, clones or updates the Xolotl
# source into ${XDG_DATA_HOME:-~/.local/share}/xolotl/src, makes a virtualenv there and installs requirements.txt,
# writes ~/.local/bin/xolotl, then runs `xolotl setup` (the model picker / downloader / builder / launcher maker)
# with the terminal as input, even when this script came in over a pipe.
#
# Safe to re-run: an existing install is updated in place.
#
# Environment overrides:
#   XOLOTL_REPO_URL  git URL to clone (default https://github.com/Indras-Mirror/Xolotl.git)
#   XOLOTL_REF       branch or tag to install (default main)
#   XOLOTL_SRC       source checkout directory (default ${XDG_DATA_HOME:-~/.local/share}/xolotl/src)
#   XOLOTL_BIN_DIR   launcher directory (default ~/.local/bin)
#   XOLOTL_NO_SETUP  set to 1 to skip running `xolotl setup`
set -eu

say() { printf 'xolotl install: %s\n' "$*"; }
die() { printf 'xolotl install: error: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# --- prerequisites -----------------------------------------------------------------------------------------------------

os_name=$(uname -s 2>/dev/null || echo unknown)
[ "$os_name" = "Linux" ] || die "this installer is for Linux (found $os_name); Windows: run install.ps1 in PowerShell, macOS is not supported"

arch=$(uname -m 2>/dev/null || echo unknown)
case "$arch" in
  x86_64|amd64) ;;
  *) die "x86_64 is required (found $arch): Xolotl's engines are built for NVIDIA x86_64 cards" ;;
esac

if ! have nvidia-smi; then
  die "NVIDIA driver not found (nvidia-smi is missing). Install the driver first:
    Ubuntu/Debian: sudo ubuntu-drivers autoinstall && reboot
    Fedora:        sudo dnf install akmod-nvidia && reboot
    Arch:          sudo pacman -S nvidia-open && reboot
  then re-run this installer."
fi
if ! nvidia-smi -L >/dev/null 2>&1; then
  die "nvidia-smi is installed but the NVIDIA driver is not working (try rebooting, or check: nvidia-smi)"
fi

if ! have git; then
  die "git is required:
    Ubuntu/Debian: sudo apt install git
    Fedora:        sudo dnf install git
    Arch:          sudo pacman -S git"
fi

if ! have python3; then
  die "python3 >= 3.10 is required:
    Ubuntu/Debian: sudo apt install python3 python3-venv python3-pip
    Fedora:        sudo dnf install python3 python3-pip
    Arch:          sudo pacman -S python python-pip"
fi
if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
  die "python3 >= 3.10 is required (found $(python3 --version 2>&1 || echo 'none')):
    Ubuntu/Debian: sudo apt install python3 python3-venv python3-pip
    Fedora:        sudo dnf install python3 python3-pip
    Arch:          sudo pacman -S python python-pip"
fi
if ! python3 -m venv --help >/dev/null 2>&1 || ! python3 -m ensurepip --version >/dev/null 2>&1; then
  die "Python venv/pip support is missing:
    Ubuntu/Debian: sudo apt install python3-venv python3-pip
    Fedora:        sudo dnf install python3-pip
    Arch:          sudo pacman -S python-pip"
fi

# --- source checkout ---------------------------------------------------------------------------------------------------

XDG_DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
SRC="${XOLOTL_SRC:-$XDG_DATA_HOME/xolotl/src}"
REPO_URL="${XOLOTL_REPO_URL:-https://github.com/Indras-Mirror/Xolotl.git}"
REF="${XOLOTL_REF:-main}"
BIN_DIR="${XOLOTL_BIN_DIR:-$HOME/.local/bin}"
VENV="$SRC/.venv"

if [ -d "$SRC/.git" ]; then
  say "updating $SRC ($REF) ..."
  git -C "$SRC" remote set-url origin "$REPO_URL" >/dev/null 2>&1 || true
  git -C "$SRC" fetch --depth 1 origin "$REF"
  git -C "$SRC" checkout -q -B "$REF" FETCH_HEAD
else
  if [ -e "$SRC" ]; then
    die "$SRC exists and is not a git checkout; move it away or set XOLOTL_SRC to another directory"
  fi
  say "cloning $REPO_URL ($REF) into $SRC ..."
  mkdir -p "$(dirname "$SRC")"
  git clone --depth 1 --branch "$REF" "$REPO_URL" "$SRC"
fi

# --- venv + Python packages --------------------------------------------------------------------------------------------

if [ ! -x "$VENV/bin/python" ]; then
  say "creating Python virtualenv in $VENV ..."
  python3 -m venv "$VENV" || die "could not create the virtualenv (Debian/Ubuntu: sudo apt install python3-venv)"
fi

if [ -f "$SRC/requirements.txt" ]; then
  say "installing Python packages (one-time; the server needs them) ..."
  if ! "$VENV/bin/python" -m pip install --disable-pip-version-check -q -r "$SRC/requirements.txt"; then
    say "warning: pip install failed (offline?); xolotl setup/list still work, but serving needs these packages."
    say "  retry later with: $VENV/bin/python -m pip install -r $SRC/requirements.txt"
  fi
fi

# --- the xolotl command ------------------------------------------------------------------------------------------------

mkdir -p "$BIN_DIR"
cat > "$BIN_DIR/xolotl" <<EOF
#!/bin/sh
# xolotl: written by install.sh (source checkout: $SRC)
XOLOTL_SRC="$SRC"
export PYTHONPATH="\$XOLOTL_SRC\${PYTHONPATH:+:\$PYTHONPATH}"
if [ -x "\$XOLOTL_SRC/.venv/bin/python" ]; then
  exec "\$XOLOTL_SRC/.venv/bin/python" -m xolotl_models "\$@"
fi
exec python3 -m xolotl_models "\$@"
EOF
chmod +x "$BIN_DIR/xolotl"
say "wrote $BIN_DIR/xolotl"

case ":${PATH:-}:" in
  *":$BIN_DIR:"*) ;;
  *)
    say "note: $BIN_DIR is not on your PATH. Add this line to ~/.profile (or ~/.bashrc):"
    say "  export PATH=\"$BIN_DIR:\$PATH\""
    ;;
esac

# --- setup walkthrough -------------------------------------------------------------------------------------------------

if [ "${XOLOTL_NO_SETUP:-0}" = "1" ]; then
  say "installed. Setup skipped (XOLOTL_NO_SETUP=1); run it with: $BIN_DIR/xolotl setup"
  exit 0
fi

say "starting xolotl setup ..."
if [ -r /dev/tty ]; then
  "$BIN_DIR/xolotl" setup < /dev/tty || say "xolotl setup exited non-zero; re-run it with: $BIN_DIR/xolotl setup"
else
  "$BIN_DIR/xolotl" setup || say "xolotl setup exited non-zero; re-run it with: $BIN_DIR/xolotl setup"
fi
