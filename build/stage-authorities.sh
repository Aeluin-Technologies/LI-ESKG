#!/bin/bash
# Stage only pinned, tracked test inputs in an isolated git archive of LI.
set -euo pipefail
gol=e27d955f0ba812b97ff6047ca79a2f8abc5fe3ac
gal=a2be7bb046064c86040136b83f96c89c55a11af2
mkdir gol-source
git -C "$1" archive "$gol" Cargo.toml rust | tar xf - -C gol-source
git -C "$2" show "$gal:schemas/spicedb/schema.zed" > gol-source/schema.zed
