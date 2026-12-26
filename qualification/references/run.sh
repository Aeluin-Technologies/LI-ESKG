#!/bin/bash
# Isolated and intentionally absent from the LI wheel and native dependency graph.
set -euo pipefail
export HOME="$TEST_TMPDIR/home"
mkdir "$HOME"
export R_LIBS_USER="$HOME/library"
mkdir "$R_LIBS_USER"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MAKEFLAGS=-j2
. /etc/os-release
export R_REPOSITORY="https://packagemanager.posit.co/cran/__linux__/$VERSION_CODENAME/2026-12-01"
sed -i 's|http://|https://|g' /etc/apt/sources.list.d/ubuntu.sources
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -qq --no-install-recommends python3 curl libuv1-dev pkg-config libfftw3-dev libgsl-dev libxml2-dev libcurl4-openssl-dev libssl-dev libglpk-dev
curl -fsSL --retry 3 https://codeload.github.com/cleanzr/exchanger/tar.gz/d3646b14bfbf4e2887fac2fe8e68f15fe0dabeee -o "$HOME/exchanger.tar.gz"
echo "bacc0edf25208c89ac22dfe4739c0568beb3bcc775b90e81e9dc91e3560dfff0  $HOME/exchanger.tar.gz" | sha256sum -c -
base=https://static.rust-lang.org/rustup/archive/1.28.2/x86_64-unknown-linux-gnu
curl -fsSL --retry 3 "$base/rustup-init" -o "$HOME/rustup-init"
curl -fsSL --retry 3 "$base/rustup-init.sha256" -o "$HOME/rustup-init.sha256"
(cd "$HOME" && sha256sum -c rustup-init.sha256 && chmod +x rustup-init && ./rustup-init -y --profile minimal --default-toolchain 1.98.1 --no-modify-path)
export PATH="$HOME/.cargo/bin:$PATH"
Rscript -e 'options(repos=c(CRAN=Sys.getenv("R_REPOSITORY")), HTTPUserAgent=sprintf("R/%s R (%s)", getRversion(), R.version$platform))
deps <- c("Rcpp","BH","RcppProgress","RcppArmadillo","coda","mcmcse","future.apply","comparator","salso","chomper")
install.packages(deps, Ncpus=3, quiet=TRUE)
stopifnot(all(vapply(deps, requireNamespace, logical(1), quietly=TRUE)))'
mkdir -p "$HOME/.R"
echo "CXX11STD = -std=gnu++17" > "$HOME/.R/Makevars"
export R_MAKEVARS_USER="$HOME/.R/Makevars"
R CMD INSTALL "$HOME/exchanger.tar.gz"
sn=/records/15888942/files/entity_linking_tabular_benchmark.zip
curl -fsSL --retry 3 "https://zenodo.org$sn?download=1" -o "$HOME/sn.zip" ||
    curl -fsSL --retry 3 "https://zenodo.org/api$sn/content" -o "$HOME/sn.zip"
PYTHONPATH=benchmarks/li-d1 python3 -B qualification/references/holdout.py "$HOME/sn.zip" "$HOME/sn.csv"
exec Rscript qualification/references/compare.R
