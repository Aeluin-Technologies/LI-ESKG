#!/bin/bash
# Keep compilation, linking, execution and optional dataset evaluation on RBE.
set -euo pipefail
export RUSTUP_HOME=/usr/local/rustup
export CARGO_HOME="$TEST_TMPDIR/cargo"
export CARGO_TARGET_DIR="$TEST_TMPDIR/target"
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_INCREMENTAL=0
export RUSTFLAGS="-D warnings"
export CARGO_BUILD_JOBS=6
cargo --version
rustc --version
if [[ "$1" == gol ]]; then
    test -f gol-source/rust/Cargo.toml || { echo "Run build/stage-authorities.sh in a clean LI archive first"; exit 1; }
    exec cargo test --locked --manifest-path qualification/gol/Cargo.toml
fi
if [[ "$1" == native ]]; then
    packages=(-p li-core -p li-factors -p li-inference -p li-model -p li-runtime -p li-storage -p li-workspace)
    cargo test --no-fail-fast --locked --no-default-features "${packages[@]}"
    rustup component add clippy
    cargo clippy --locked --no-default-features "${packages[@]}" --all-targets -- -D warnings
    exit 0
fi

export HOME="$TEST_TMPDIR/home"
mkdir -p "$HOME" "$TEST_TMPDIR/bin"
export PATH="$TEST_TMPDIR/bin:$PATH"
curl -fsSL --retry 3 https://github.com/astral-sh/uv/releases/download/0.13.10/uv-x86_64-unknown-linux-gnu.tar.gz -o "$TEST_TMPDIR/uv.tar.gz"
echo "bf65ac1a0af10f92c522d91ac096c7c0a39657647b155577e7836c2cbbb4526c  $TEST_TMPDIR/uv.tar.gz" | sha256sum -c -
tar xf "$TEST_TMPDIR/uv.tar.gz" --strip-components=1 -C "$TEST_TMPDIR/bin" uv-x86_64-unknown-linux-gnu/uv
export UV_PROJECT_ENVIRONMENT="$TEST_TMPDIR/venv"
export UV_SYSTEM_CERTS=true
uv sync --project providers/splink --python 3.13 --locked --no-dev --no-install-project --no-build
export PYO3_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
cargo build --locked -p licorne --features pyo3/extension-module
ln -s "$CARGO_TARGET_DIR/debug/liblicorne.so" "$TEST_TMPDIR/bin/licorne.so"
export PYTHONPATH="$PWD/providers/splink/src:$TEST_TMPDIR/bin"
export PYTHONDONTWRITEBYTECODE=1
if [[ "$1" == retrieval ]]; then
    export PYTHONPATH="$PWD/benchmarks/li-d1:$PYTHONPATH"
    exec "$PYO3_PYTHON" -B benchmarks/identity/retrieval_v3.py
fi
"$PYO3_PYTHON" -m unittest discover -s providers/splink/tests
"$PYO3_PYTHON" -m unittest discover -s providers/splink/integration
