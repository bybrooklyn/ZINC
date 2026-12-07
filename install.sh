#!/usr/bin/env bash
set -euo pipefail

# q4z native installer: installs Zig locally, compiles q4z with -Dcpu=native,
# runs hardware preflight, and guides model + coding-agent setup.

Q4Z_HOME="${Q4Z_HOME:-$HOME/.q4z}"
Q4Z_BIN_DIR="${Q4Z_BIN_DIR:-$HOME/.local/bin}"
ZIG_VER="0.17.1"
MODEL_REPO="OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"

bold() { printf '\033[1m%s\033[0m\n' "$*"; }
step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

ARCH="$(uname -m)"
OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
if [ "$OS" != "linux" ]; then
  echo "q4z: Linux installer only for now (Windows install.ps1 coming next)." >&2
  exit 1
fi

case "$ARCH" in
  x86_64|amd64) ZIG_ARCH="x86_64" ;;
  aarch64|arm64) ZIG_ARCH="aarch64" ;;
  *) echo "q4z: unsupported CPU arch '$ARCH'" >&2; exit 1 ;;
esac

mkdir -p "$Q4Z_HOME/toolchain" "$Q4Z_HOME/models" "$Q4Z_BIN_DIR"

step "1/4 Checking Zig $ZIG_VER toolchain (bundles Zig + C23 Clang + ASM + linker)"
ZIG_BIN="$(command -v zig || true)"
if [ -z "$ZIG_BIN" ]; then
  ZIG_DIR="$Q4Z_HOME/toolchain/zig-${ZIG_ARCH}-linux-${ZIG_VER}"
  if [ ! -x "$ZIG_DIR/zig" ]; then
    ZIG_TAR="$Q4Z_HOME/toolchain/zig-${ZIG_ARCH}-linux-${ZIG_VER}.tar.xz"
    ZIG_URL="https://ziglang.org/download/${ZIG_VER}/zig-${ZIG_ARCH}-linux-${ZIG_VER}.tar.xz"
    echo "Downloading Zig $ZIG_VER to $Q4Z_HOME/toolchain ..."
    curl -fsSL "$ZIG_URL" -o "$ZIG_TAR"
    if command -v sha256sum >/dev/null 2>&1; then
      EXPECTED_SHA="$(curl -fsSL https://ziglang.org/download/index.json | grep -A3 "zig-${ZIG_ARCH}-linux-${ZIG_VER}.tar.xz" | grep '"shasum"' | head -n1 | cut -d'"' -f4 || true)"
      if [ -n "$EXPECTED_SHA" ]; then
        echo "$EXPECTED_SHA  $ZIG_TAR" | sha256sum -c -
      fi
    fi
    tar -xJf "$ZIG_TAR" -C "$Q4Z_HOME/toolchain"
    rm -f "$ZIG_TAR"
  fi
  ZIG_BIN="$ZIG_DIR/zig"
fi
echo "Using: $("$ZIG_BIN" version) ($ZIG_BIN)"

step "2/4 Building q4z with -Dcpu=native --release=fast"
SRC_DIR="$(pwd)"
if [ ! -f "$SRC_DIR/build.zig" ]; then
  SRC_DIR="$Q4Z_HOME/src"
  if [ -d "$SRC_DIR/.git" ]; then
    git -C "$SRC_DIR" pull --ff-only
  else
    git clone --depth 1 https://github.com/bybrooklyn/qwen4.zig.git "$SRC_DIR"
  fi
fi
(cd "$SRC_DIR" && "$ZIG_BIN" build -Dcpu=native --release=fast)
install -m 755 "$SRC_DIR/zig-out/bin/q4z" "$Q4Z_BIN_DIR/q4z"
echo "Installed: $Q4Z_BIN_DIR/q4z"

step "3/4 Running hardware preflight"
"$Q4Z_BIN_DIR/q4z" preflight --no-bench || true

step "4/4 Setup: model, experts, MTP head, devices, context, coding agents"
# the wizard reads answers from the terminal, so it works under `curl ... | bash` too
if [ -r /dev/tty ] && [ -w /dev/tty ]; then
  "$Q4Z_BIN_DIR/q4z" wizard </dev/tty || true
else
  cat <<EOF

No terminal to ask questions on; run the setup later with:  q4z wizard
It downloads $MODEL_REPO (q4z pull), builds the experts file (q4z calib, q4z quant
--bitplane), fetches the MTP head (q4z pull --mtp) and picks devices and context.
Then:  q4z serve   and   q4z claude | codex | opencode | pi

EOF
fi

if ! command -v q4z >/dev/null 2>&1; then
  echo "Tip: add ~/.local/bin to your PATH:"
  echo '  export PATH="$HOME/.local/bin:$PATH"'
fi
bold "q4z install complete."
