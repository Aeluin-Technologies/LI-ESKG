#!/usr/bin/env bash
# Verify the production scalar helpers and prove the negative controls fail.
set -euo pipefail

cd "$(dirname "$0")/../src"
revision=426d8b01e7ffb910a36c15e1f870ff985bb61eef
verus --version --output-json | jq -es --arg revision "$revision" '
    if length != 1 then error("expected one report") else .[0] end |
    .verus.commit == $revision and .verus.version == "0.2026.10.04.426d8b0"
    and (.verus.toolchain | startswith("1.98.1-"))
' >/dev/null

verus --no-cheating --edition=2024 proof.rs --output-json | jq -es '
    if length != 1 then error("expected one report") else .[0] end |
    .["func-details"] as $functions |
    .["verification-results"] |
    .success and .["is-verifying-entire-crate"] and
    .verified == 7 and .errors == 0 and
    all(["checks::row_step", "checks::independent", "bounded_offset",
         "no_reinforcement", "accepted", "unique"][]; . as $name | $functions | has("proof::" + $name))
' >/dev/null
echo '7 Verus obligations verified'

scratch=$(mktemp -d)
trap 'rm -f "$scratch/proof.rs" "$scratch/checks.rs" "$scratch/result.json" "$scratch/diagnostics"; rmdir "$scratch"' EXIT
cp proof.rs "$scratch/proof.rs"
reject_mutation() {
    local label=$1 replacement=$2
    sed "$replacement" checks.rs > "$scratch/checks.rs"
    if verus --no-cheating --edition=2024 "$scratch/proof.rs" --output-json > "$scratch/result.json" 2> "$scratch/diagnostics"; then
        echo "Unexpected verification success for $label" >&2
        exit 1
    fi
    if ! jq -es 'if length != 1 then error("expected one report") else .[0] end |
        .["verification-results"] | .success == false and
        .["encountered-vir-error"] == false and .errors == 1 and
        .verified == 6' "$scratch/result.json" >/dev/null ||
        ! grep -q 'postcondition not satisfied' "$scratch/diagnostics"; then
        cat "$scratch/diagnostics" >&2
        exit 1
    fi
    echo "Rejected $label"
}
reject_mutation coordinate 's/if digit >= width {/if digit > width {/'
reject_mutation overflow 's/base.checked_add(digit)/Some(base.wrapping_add(digit))/'
reject_mutation reuse 's/^    !consumed && !feedback$/    !feedback/'
reject_mutation feedback 's/^    !consumed && !feedback$/    !consumed/'
