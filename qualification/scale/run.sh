#!/bin/bash
# Keep the resource probe out of default developer test runs.
set -euo pipefail
export RUSTUP_HOME=/usr/local/rustup
export CARGO_HOME="$TEST_TMPDIR/cargo"
export CARGO_TARGET_DIR="$TEST_TMPDIR/target"
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=6
export RUSTFLAGS="-D warnings"
mkdir "$TEST_TMPDIR/scale"
cp -RL Cargo.toml Cargo.lock crates benchmarks python "$TEST_TMPDIR/scale/"
cp qualification/scale/population_scale.rs "$TEST_TMPDIR/scale/crates/li-inference/tests/"
cd "$TEST_TMPDIR/scale"
cargo --config 'profile.dev.package.li-inference.opt-level=3' test --locked -p li-inference --test population_scale -- --nocapture
