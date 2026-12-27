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
if [[ "$1" == general_core ]]; then
    cargo test --locked -p li-core
    rustup component add clippy
    exec cargo clippy --locked -p li-core --all-targets -- -D warnings
fi
if [[ "$1" == native ]]; then
    packages=(-p li-core -p li-factors -p li-inference -p li-model -p li-runtime -p li-storage -p li-workspace)
    cargo test --locked --no-default-features -p li-inference --test methods -- --nocapture --test-threads=1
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
if [[ "$1" == magellan_catalogue ]]; then
    exec uv run --no-project --python 3.13 python -B benchmarks/identity/general/magellan.py
fi
if [[ "$1" == general ]]; then
    exec bash build/general.sh "$@"
fi
if [[ "$1" == general_sources ]]; then
    exec uv run --no-project --python 3.13 python -B benchmarks/identity/general/sources.py
fi
if [[ "$1" == legacy_candidates ]]; then
    cd benchmarks/li-d1/successor
    uv sync --project candidates --python 3.13 --locked --no-install-project --no-build
    exec "$UV_PROJECT_ENVIRONMENT/bin/python" -B -m unittest candidates.test_candidates -v
fi
if [[ "$1" == workspace ]]; then
    # Match the existing all-feature CI, including RocksDB's bindgen build.
    sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -qq --no-install-recommends libclang-dev
    uv sync --project python --python 3.13 --frozen --no-install-project --no-build
    export PYO3_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
    export LD_LIBRARY_PATH="$(dirname "$(readlink -f "$PYO3_PYTHON")")/../lib"
    rustup component add clippy
    cargo clippy --workspace --locked --all-targets --all-features -- -D warnings
    cargo test --workspace --all-features --locked --no-fail-fast
    cargo build --locked -p licorne --features pyo3/extension-module,rocksdb
    ln -s "$CARGO_TARGET_DIR/debug/liblicorne.so" "$TEST_TMPDIR/bin/licorne.so"
    export PYTHONPATH="$TEST_TMPDIR/bin"
    exec "$PYO3_PYTHON" -B -m pytest -p no:cacheprovider python/tests
fi
uv sync --project providers/splink --python 3.13 --locked --no-dev --no-install-project --no-build
export PYO3_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
if [[ "$1" == population || "$1" == balanced || "$1" == latent ]]; then
    cargo --config 'profile.dev.package.li-inference.opt-level=3' build --locked -p licorne --features pyo3/extension-module
else
    cargo build --locked -p licorne --features pyo3/extension-module
fi
ln -s "$CARGO_TARGET_DIR/debug/liblicorne.so" "$TEST_TMPDIR/bin/licorne.so"
export PYTHONPATH="$PWD/providers/splink/src:$TEST_TMPDIR/bin"
export PYTHONDONTWRITEBYTECODE=1
if [[ "$1" == partitions || "$1" == cohorts ]]; then
    export PYTHONPATH="$PWD/benchmarks/li-d1:$PWD/providers/splink/integration:$PYTHONPATH"
    "$PYO3_PYTHON" -B -m unittest discover -s benchmarks/identity -p test_metrics.py
    exec "$PYO3_PYTHON" -B benchmarks/identity/partitions.py "$1"
fi
if [[ "$1" == spicedb || "$1" == publication ]]; then
    curl -fsSL --retry 3 https://github.com/authzed/spicedb/releases/download/v1.56.2/spicedb_1.56.2_linux_amd64.tar.gz -o "$TEST_TMPDIR/spice.tar.gz"
    echo "490dd2f91b5ef3a7afab600949f605a3db4d72eaa34e8b4172b38f20d1a3e477  $TEST_TMPDIR/spice.tar.gz" | sha256sum -c -
    tar xf "$TEST_TMPDIR/spice.tar.gz" -C "$TEST_TMPDIR/bin" spicedb
    export PYTHONPATH="$PWD/providers/splink/integration:$PYTHONPATH"
    if [[ "$1" == spicedb ]]; then
        exec "$PYO3_PYTHON" -B qualification/spicedb/check.py
    fi
    sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -qq --no-install-recommends postgresql-15 util-linux
    uv pip install --python "$PYO3_PYTHON" --no-build 'psycopg[binary]==3.2.10'
    export PGUSER=postgres PGDATABASE=postgres
    PGHOST=$(mktemp -d /tmp/li-pg.XXXXXXXX)
    export PGHOST
    chown postgres "$PGHOST"
    /usr/sbin/runuser -u postgres -- /usr/lib/postgresql/15/bin/initdb -D "$PGHOST/data" --auth-local=trust --auth-host=reject --encoding=UTF8 --locale=C
    control=(/usr/sbin/runuser -u postgres -- /usr/lib/postgresql/15/bin/pg_ctl -D "$PGHOST/data")
    "${control[@]}" -o "-k $PGHOST -c listen_addresses=''" -l "$PGHOST/server.log" -w start
    export LI_PG_HANDOFF="$PGHOST"
    stop_publication_fixture() {
        if [[ -f "$PGHOST/data/postmaster.pid" ]]; then
            "${control[@]}" -m fast -w stop
        fi
        if [[ -f "$PGHOST/standby/postmaster.pid" ]]; then
            /usr/sbin/runuser -u postgres -- /usr/lib/postgresql/15/bin/pg_ctl -D "$PGHOST/standby" -m fast -w stop
        fi
    }
    trap stop_publication_fixture EXIT
    export PYTHONPATH="$PWD/providers/postgres:$PYTHONPATH"
    "$PYO3_PYTHON" -B qualification/spicedb/publication.py
    exit 0
fi
if [[ "$1" == stability || "$1" == exchangeable || "$1" == temperature || "$1" == compare_priors ]]; then
    export OPENBLAS_NUM_THREADS=1
    export PYTHONPATH="$PWD/benchmarks/li-d1:$PYTHONPATH"
    uv pip install --python "$PYO3_PYTHON" --no-build numpy==2.3.5
    "$PYO3_PYTHON" -B -m unittest discover -s benchmarks/identity -p test_stability.py
    export PYTHONPATH="$PWD/providers/splink/integration:$PYTHONPATH"
    exec "$PYO3_PYTHON" -B "benchmarks/identity/$1.py"
fi
if [[ "$1" == population || "$1" == balanced ]]; then
    export OPENBLAS_NUM_THREADS=1
    export PYTHONPATH="$PWD/benchmarks/li-d1:$PWD/providers/splink/integration:$PYTHONPATH"
    uv pip install --python "$PYO3_PYTHON" --no-build numpy==2.3.5
    "$PYO3_PYTHON" -B -m unittest discover -s benchmarks/identity -p 'test_population*.py'
    if [[ "$1" == balanced ]]; then
        exec "$PYO3_PYTHON" -B benchmarks/identity/population.py "--${3:-balanced}" "$2"
    fi
    exec "$PYO3_PYTHON" -B benchmarks/identity/population.py
fi
if [[ "$1" == latent || "$1" == variational || "$1" == channel_audit ]]; then
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
    export PYTHONPATH="$PWD/benchmarks/li-d1:$PWD/providers/splink/integration:$PYTHONPATH"
    uv pip install --python "$PYO3_PYTHON" --no-build numpy==2.3.5 scipy==1.16.3 arviz==0.22.0
    "$PYO3_PYTHON" -B -m unittest discover -s benchmarks/identity -p 'test_latent*.py'
    if [[ "$1" == variational ]]; then
        "$PYO3_PYTHON" -B -m unittest discover -s benchmarks/identity -p test_variational.py
    fi
    exec "$PYO3_PYTHON" -B "benchmarks/identity/$1.py" "${@:2}"
fi
if [[ "$1" == population_candidates ]]; then
    export PYTHONPATH="$PWD/benchmarks/li-d1:$PYTHONPATH"
    "$PYO3_PYTHON" -B -m unittest discover -s benchmarks/identity -p test_population_candidates.py
    exec "$PYO3_PYTHON" -B benchmarks/identity/population_candidates.py
fi
if [[ "$1" == panels ]]; then
    export PYTHONPATH="$PWD/benchmarks/li-d1:$PYTHONPATH"
    exec "$PYO3_PYTHON" -B benchmarks/identity/ordered.py
fi
if [[ "$1" == retrieval ]]; then
    export PYTHONPATH="$PWD/benchmarks/li-d1:$PYTHONPATH"
    exec "$PYO3_PYTHON" -B benchmarks/identity/retrieval_v3.py
fi
"$PYO3_PYTHON" -m unittest discover -s providers/splink/tests
"$PYO3_PYTHON" -m unittest discover -s providers/splink/integration
