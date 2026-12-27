#!/bin/bash
# Called only by the remote qualification harness.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
uv sync --project benchmarks/identity/general --python 3.13.18 --locked --no-install-project --no-build
export PYO3_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
cargo --config 'profile.dev.package.li-inference.opt-level=3' \
    --config 'profile.dev.package.li-core.opt-level=3' build --locked -p licorne --features pyo3/extension-module
ln -s "$CARGO_TARGET_DIR/debug/liblicorne.so" "$TEST_TMPDIR/bin/licorne.so"
export PYTHONPATH="$PWD/benchmarks/identity:$PWD/benchmarks/li-d1:$PWD/providers/splink/integration:$PWD/providers/splink/src:$TEST_TMPDIR/bin"
shift
case "$1" in
    collision)
        "$PYO3_PYTHON" -B -m unittest general.test_collision
        exec "$PYO3_PYTHON" -B -m general.collision ;;
    truth_ceiling_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_truth_ceiling ;;
    truth_overlap_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_truth_overlap ;;
    truth_population_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_truth_population ;;
    truth_reseating_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_truth_reseating ;;
    truth_reseat_oracle_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_truth_reseat_oracle ;;
    truth_reseat_oracle|truth_reseating|truth_population) exec "$PYO3_PYTHON" -B -m "general.$1" "${@:2}" ;;
    truth_recovery_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_truth_recovery ;;
    truth_transfer_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_truth_transfer ;;
    truth_recovery|truth_transfer) exec "$PYO3_PYTHON" -B -m "general.$1" ;;
    truth_calibration_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_truth_calibration ;;
    truth_scale_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_truth_scale ;;
    truth_comparison_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_truth_comparison ;;
    truth_comparison|truth_scale) exec "$PYO3_PYTHON" -B -m "general.$1" "${@:2}" ;;
    truth_oracle) exec "$PYO3_PYTHON" -B -m general.truth_oracle ;;
    truth_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_truth ;;
    truth_methods_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_truth_methods ;;
    transfer_oracle) exec "$PYO3_PYTHON" -B -m general.transfer_oracle ;;
    transfer_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_transfer general.test_transfer_panel ;;
    continuous_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_continuous general.test_continuous_recovery ;;
    continuous_recovery) exec "$PYO3_PYTHON" -B -m general.continuous_recovery ;;
    continuous_oracle) exec "$PYO3_PYTHON" -B -m general.continuous_oracle ;;
    resolution_recovery) exec "$PYO3_PYTHON" -B -m general.resolution_recovery ;;
    resolution_oracle) exec "$PYO3_PYTHON" -B -m general.resolution_oracle ;;
    resolution_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_resolution general.test_source_resolution general.test_resolution_panel ;;
    nested_oracle) exec "$PYO3_PYTHON" -B -m general.nested_oracle ;;
    nested_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_nested general.test_nested_panel ;;
    key_oracle) exec "$PYO3_PYTHON" -B -m general.key_oracle ;;
    key_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_key general.test_key_panel ;;
    collision_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_collision ;;
    independent_oracle) exec "$PYO3_PYTHON" -B -m general.independent_oracle ;;
    independent_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_independent general.test_independent_audit ;;
    independent_study|independent_scale) exec "$PYO3_PYTHON" -B -m "general.$1" "$2" ;;
    recovery|recovery_extension)
        study=H1
        if [[ "$1" == recovery_extension ]]; then study=H2; fi
        "$PYO3_PYTHON" -B -m unittest general.test_recovery
        exec "$PYO3_PYTHON" -B -m general.recovery "$study" ;;
    recovery_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_recovery ;;
    orbit)
        "$PYO3_PYTHON" -B -m unittest general.test_orbit
        exec "$PYO3_PYTHON" -B -m general.orbit ;;
    pair_study)
        "$PYO3_PYTHON" -B -m unittest general.test_pair_diagnostics
        exec "$PYO3_PYTHON" -B -m general.pair_study ;;
    sample_risk_study)
        "$PYO3_PYTHON" -B -m unittest general.test_sample_risk_study
        exec "$PYO3_PYTHON" -B -m general.sample_risk_study ;;
    sample_risk_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_sample_risk_study ;;
    sample_risk_oracle)
        "$PYO3_PYTHON" -B -m unittest general.test_sample_risk
        exec "$PYO3_PYTHON" -B -m general.test_sample_risk ;;
    subset_study)
        "$PYO3_PYTHON" -B -m unittest general.test_subset_study
        exec "$PYO3_PYTHON" -B -m general.subset_study ;;
    subset_exhaustive) exec "$PYO3_PYTHON" -B -m general.subset_exhaustive ;;
    subset_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_subset_study ;;
    subset_oracle)
        "$PYO3_PYTHON" -B -m unittest general.test_subset
        exec "$PYO3_PYTHON" -B -m general.test_subset ;;
    learning)
        "$PYO3_PYTHON" -B -m unittest general.test_learning_simulation
        exec "$PYO3_PYTHON" -B -m general.learning ;;
    learning_oracle)
        "$PYO3_PYTHON" -B -m unittest general.test_learning
        exec "$PYO3_PYTHON" -B -m general.test_learning ;;
    token_oracle) exec "$PYO3_PYTHON" -B -m general.token_oracle ;;
    fitted_oracle) exec "$PYO3_PYTHON" -B -m general.fitted_oracle ;;
    conditional_oracle) exec "$PYO3_PYTHON" -B -m general.conditional_oracle ;;
    conditional_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_conditional general.test_conditional_panel ;;
    conditional_wire) exec "$PYO3_PYTHON" -B -m unittest general.test_conditional_wire ;;
    fitted_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_fitted_copy general.test_fitted_grid general.test_fitted_panel ;;
    token_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_token_copy general.test_token_panel ;;
    pair_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_pair_condition general.test_pair_diagnostics ;;
    pair_oracle) exec "$PYO3_PYTHON" -B -m general.pair_oracle ;;
    token_wire) exec "$PYO3_PYTHON" -B -m unittest general.test_token_wire ;;
    forest_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_forest ;;
    literal_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_literal general.test_group ;;
    oracle)
        "$PYO3_PYTHON" -B -m unittest general.test_posterior general.test_channels general.test_synthetic
        exec "$PYO3_PYTHON" -B -m general.oracle ;;
    mannheim)
        for key in abt-buy amazon-google dblp-acm dblp-scholar; do
            "$PYO3_PYTHON" -B -m general.public "mannheim-$key"
        done ;;
    public_tests) exec "$PYO3_PYTHON" -B -m unittest general.test_magellan general.test_public general.test_retrieval general.test_evaluation ;;
    rescue)
        "$PYO3_PYTHON" -B -m unittest general.test_rescue
        exec "$PYO3_PYTHON" -B -m general.rescue "${@:2}" ;;
    design)
        "$PYO3_PYTHON" -B -m unittest general.test_design
        exec "$PYO3_PYTHON" -B -m general.design "${@:2}" ;;
    methods|synthetic|scale|public|magellan|literal|group|forest_panel|pair_panel|token_panel|fitted_panel|conditional_panel|key_panel|nested_panel|resolution_panel|transfer_panel) exec "$PYO3_PYTHON" -B -m "general.$1" "${@:2}" ;;
    *) exit 2 ;;
esac
