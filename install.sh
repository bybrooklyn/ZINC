#!/usr/bin/env bash
set -euo pipefail

# ZInC native installer: installs Zig locally, compiles zn with -Dcpu=native,
# runs hardware preflight, and guides model + coding-agent setup.

# same choice as the binary (config.dataDirName); it cannot be overridden
DATA_DIR="$HOME/.zinc"
if [[ ! -e "$DATA_DIR" && -e "$HOME/.q4z" ]]; then DATA_DIR="$HOME/.q4z"; fi
ZINC_BIN_DIR="${ZINC_BIN_DIR:-$HOME/.local/bin}"
ZIG_VER="0.17.1"
ZIG_MIN="0.17.0" # build.zig.zon minimum_zig_version
MODEL_REPO="OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"

bold() { printf '\033[1m%s\033[0m\n' "$*"; }
step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

ARCH="$(uname -m)"
OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
if [ "$OS" != "linux" ]; then
  echo "zn: this installer is Linux only (zn does not build on Windows yet)." >&2
  exit 1
fi

case "$ARCH" in
  x86_64|amd64) ZIG_ARCH="x86_64" ;;
  aarch64|arm64) ZIG_ARCH="aarch64" ;;
  *) echo "zn: unsupported CPU arch '$ARCH'" >&2; exit 1 ;;
esac

mkdir -p "$DATA_DIR/toolchain" "$DATA_DIR/models" "$ZINC_BIN_DIR"

# a prerelease of ZIG_MIN (0.17.0-dev...) is older than ZIG_MIN
zig_new_enough() {
  local v
  v="$("$1" version 2>/dev/null)" || return 1
  case "$v" in "$ZIG_MIN"-*) return 1 ;; esac
  [ "$(printf '%s\n' "$ZIG_MIN" "${v%%-*}" | sort -V | head -n1)" = "$ZIG_MIN" ]
}

step "1/4 Checking Zig $ZIG_VER toolchain (bundles Zig + C23 Clang + ASM + linker)"
ZIG_BIN="$(command -v zig || true)"
if [ -n "$ZIG_BIN" ] && ! zig_new_enough "$ZIG_BIN"; then
  echo "$ZIG_BIN is older than Zig $ZIG_MIN; using a local $ZIG_VER instead."
  ZIG_BIN=""
fi
if [ -z "$ZIG_BIN" ]; then
  ZIG_DIR="$DATA_DIR/toolchain/zig-${ZIG_ARCH}-linux-${ZIG_VER}"
  if [ ! -x "$ZIG_DIR/zig" ]; then
    ZIG_TAR="$DATA_DIR/toolchain/zig-${ZIG_ARCH}-linux-${ZIG_VER}.tar.xz"
    ZIG_URL="https://ziglang.org/download/${ZIG_VER}/zig-${ZIG_ARCH}-linux-${ZIG_VER}.tar.xz"
    echo "Downloading Zig $ZIG_VER to $DATA_DIR/toolchain ..."
    curl -fsSL "$ZIG_URL" -o "$ZIG_TAR"
    if command -v sha256sum >/dev/null 2>&1; then
      EXPECTED_SHA="$(curl -fsSL https://ziglang.org/download/index.json | grep -A3 "zig-${ZIG_ARCH}-linux-${ZIG_VER}.tar.xz" | grep '"shasum"' | head -n1 | cut -d'"' -f4 || true)"
      if [ -n "$EXPECTED_SHA" ]; then
        echo "$EXPECTED_SHA  $ZIG_TAR" | sha256sum -c -
      fi
    fi
    tar -xJf "$ZIG_TAR" -C "$DATA_DIR/toolchain"
    rm -f "$ZIG_TAR"
  fi
  ZIG_BIN="$ZIG_DIR/zig"
fi
echo "Using: $("$ZIG_BIN" version) ($ZIG_BIN)"

step "2/4 Building zn with -Dcpu=native --release=fast"
SRC_DIR="$(pwd)"
if [ ! -f "$SRC_DIR/build.zig" ]; then
  SRC_DIR="$DATA_DIR/src"
  if [ -d "$SRC_DIR/.git" ]; then
    git -C "$SRC_DIR" pull --ff-only
  else
    git clone --depth 1 https://github.com/bybrooklyn/ZInC.git "$SRC_DIR"
  fi
fi
(cd "$SRC_DIR" && "$ZIG_BIN" build -Dcpu=native --release=fast)
install -m 755 "$SRC_DIR/zig-out/bin/zn" "$ZINC_BIN_DIR/zn"
echo "Installed: $ZINC_BIN_DIR/zn"
# the command was `zinc` (and `q4z` before it): drop the old q4z, keep `zinc` as a link for this release
rm -f "$ZINC_BIN_DIR/q4z"
if [ -e "$ZINC_BIN_DIR/zinc" ] || [ -L "$ZINC_BIN_DIR/zinc" ]; then
  ln -sfn zn "$ZINC_BIN_DIR/zinc"
  echo "Linked: $ZINC_BIN_DIR/zinc -> zn (the old name; it goes away next release)"
fi

step "3/4 Running hardware preflight"
"$ZINC_BIN_DIR/zn" preflight --no-bench || true

step "4/4 Setup: model, experts, MTP head, devices, context, coding agents"
# the wizard reads answers from the terminal, so it works under `curl ... | bash` too
if [ -r /dev/tty ] && [ -w /dev/tty ]; then
  "$ZINC_BIN_DIR/zn" wizard </dev/tty || true
else
  cat <<EOF

No terminal to ask questions on; run the setup later with:  zn wizard
It offers to download $MODEL_REPO (zn pull --run, ~104 GiB), build the
experts file (zn quant --bitplane) and fetch the MTP head (zn pull --mtp), and picks
devices and context. It does not calibrate: that is zn calib with a text of your own.
Then:  zn serve   and   zn claude | codex | opencode | pi

EOF
fi

if ! command -v zn >/dev/null 2>&1; then
  echo "Tip: add ~/.local/bin to your PATH:"
  echo '  export PATH="$HOME/.local/bin:$PATH"'
fi
bold "ZInC install complete."
