#!/usr/bin/env bash
# Verify the production scalar helpers and prove the negative controls fail.
set -euo pipefail

cd "$(dirname "$0")/../src/ledger"
revision=426d8b01e7ffb910a36c15e1f870ff985bb61eef
verus --version --output-json | jq -es --arg revision "$revision" '
    if length != 1 then error("expected one report") else .[0] end |
    .verus.commit == $revision and .verus.version == "0.2026.10.04.426d8b0"
    and (.verus.toolchain | startswith("1.98.1-"))
' >/dev/null

verus --edition=2024 proof.rs --output-json | jq -es '
    if length != 1 then error("expected one report") else .[0] end |
    .["func-details"] as $functions |
    .["verification-results"] |
    .success and .["is-verifying-entire-crate"] and
    .verified == 17 and .errors == 0 and
    all(["checks::reconciled_epoch", "successor_fences_old_writer",
         "checks::visible", "administrative_supersession", "checks::issued", "checks::unissued", "checks::follows",
         "checks::supports", "checks::at_anchor", "all_time_issuance",
         "replay_frontier", "merge_cannot_support_itself",
         "reversal_is_not_fresh", "confirmed_head_is_exact",
         "replay_step_is_monotone"][]; . as $name | $functions | has("proof::" + $name))
' >/dev/null
echo '17 Verus obligations verified'

scratch=$(mktemp -d)
trap 'rm -f "$scratch/proof.rs" "$scratch/checks.rs" "$scratch/result.json" "$scratch/diagnostics"; rmdir "$scratch"' EXIT
cp proof.rs "$scratch/proof.rs"
reject_mutation() {
    local label=$1 replacement=$2
    sed "$replacement" checks.rs > "$scratch/checks.rs"
    if verus --edition=2024 "$scratch/proof.rs" --output-json > "$scratch/result.json" 2> "$scratch/diagnostics"; then
        echo "Unexpected verification success for $label" >&2
        exit 1
    fi
    if ! jq -es 'if length != 1 then error("expected one report") else .[0] end |
        .["verification-results"] | .success == false and
        .["encountered-vir-error"] == false and .errors == 1 and
        .verified == 16' "$scratch/result.json" >/dev/null ||
        ! grep -q 'postcondition not satisfied' "$scratch/diagnostics"; then
        cat "$scratch/diagnostics" >&2
        exit 1
    fi
    echo "Rejected $label"
}
reject_mutation issuance 's/if id > prior { id } else { prior }/id/'
reject_mutation tombstones 's/!live && !reverted/!live/'
reject_mutation self-support 's/^    merge != association && (current || staged)$/    current || staged/'
reject_mutation epoch 's/^        epoch <= ceiling$/        true/'
reject_mutation digest 's/^    observed == trusted && remaining == 0 && !extra && digest$/    observed == trusted \&\& remaining == 0 \&\& !extra/'
reject_mutation overlap 's/^        Some(close) => begin <= cut .*cut < close,$/        Some(close) => begin <= cut \&\& cut <= close,/'
reject_mutation gap 's/if sequence.checked_add(1) == Some(proposed)/if sequence.checked_add(2) == Some(proposed)/'
