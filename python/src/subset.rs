//! Private typed X1 reference, without a receipt or publication route.
use std::cell::Cell;

use li_core::dependence::{Projection, wire};
use li_core::partition::Selection;
use li_inference::population::general::subset::empirical::{Sample, minimize};
use li_inference::population::general::subset::{
    Problem, Reference, reference,
};
use pyo3::prelude::*;
use pyo3::types::PyString;
use serde::{Deserialize, Serialize};

use crate::dependence::{decode, text};
use crate::errors::value_error;

const INVALID: &str = "invalid or unavailable subset reference";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    projection: Projection,
    selection: Selection,
    actions: Vec<Vec<usize>>,
    merge_cost: f64,
    split_cost: f64,
    work: u64,
    bytes: u64,
}

#[derive(Serialize)]
struct Output {
    origin: &'static str,
    publishable: bool,
    log_evidence: f64,
    counts: Vec<f64>,
    scenarios: Vec<f64>,
    probabilities: Vec<f64>,
    complements: Vec<f64>,
    minimum: [f64; 3],
    runner_up: [f64; 3],
    risks: Vec<[f64; 3]>,
    work: u64,
    bytes: u64,
}

fn solve(input: Input) -> PyResult<String> {
    let p = Problem {
        projection: &input.projection,
        selection: input.selection,
        actions: &input.actions,
        merge_cost: input.merge_cost,
        split_cost: input.split_cost,
        work: input.work,
        bytes: input.bytes,
    };
    let polls = Cell::new(0u32);
    let Reference {
        log_evidence,
        counts,
        scenarios,
        probabilities,
        complements,
        minimum,
        runner_up,
        risks,
        work,
        bytes,
    } = reference(&p, || {
        polls.set(polls.get().wrapping_add(1));
        !polls.get().is_multiple_of(256) ||
            Python::attach(|py| py.check_signals().is_ok())
    })
    .map_err(|_| value_error(INVALID))?;
    let output = Output {
        origin: "private_subset_v1",
        publishable: false,
        log_evidence,
        counts,
        scenarios,
        probabilities,
        complements,
        minimum,
        runner_up,
        risks,
        work,
        bytes,
    };
    wire::encode_bounded(&output, 256 * 1024).map_err(|_| value_error(INVALID))
}

/// Summarize an authorized complete population of at most twelve rows.
/// Loss triples are symmetric Binder, weighted Binder and normalized VI.
/// The caller must protect every statistic and revalidate permission.
#[pyfunction]
pub(crate) fn general_subset_v1(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    py.check_signals()?;
    let input: Input = decode(text(request)?)?;
    let result = py.detach(move || solve(input))?;
    py.check_signals()?;
    Ok(result)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Draws {
    draws: Vec<Vec<usize>>,
    merge_cost: f64,
    split_cost: f64,
    work: u64,
    bytes: u64,
}

#[derive(Serialize)]
struct Choices {
    origin: &'static str,
    publishable: bool,
    abstain: bool,
    minimum: [f64; 3],
    runner_up: [f64; 3],
    labels: [Option<Vec<usize>>; 3],
    work: u64,
    bytes: u64,
}

fn empirical(input: Draws) -> PyResult<String> {
    let p = Sample {
        draws: &input.draws,
        merge_cost: input.merge_cost,
        split_cost: input.split_cost,
        work: input.work,
        bytes: input.bytes,
    };
    let polls = Cell::new(0u32);
    let r = minimize(&p, || {
        polls.set(polls.get().wrapping_add(1));
        !polls.get().is_multiple_of(256) ||
            Python::attach(|py| py.check_signals().is_ok())
    })
    .map_err(|_| value_error(INVALID))?;
    let output = Choices {
        origin: "private_sample_risk_v1",
        publishable: false,
        abstain: true,
        minimum: r.minimum,
        runner_up: r.runner_up,
        labels: r.labels,
        work: r.work,
        bytes: r.bytes,
    };
    wire::encode_bounded(&output, 16 * 1024).map_err(|_| value_error(INVALID))
}

/// Compare private empirical optima from authorized equal-weight draws.
/// Hypothetical labels are confidential and carry no publication rights.
#[pyfunction]
pub(crate) fn general_sample_risk_v1(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    py.check_signals()?;
    let input: Draws = decode(text(request)?)?;
    let result = py.detach(move || empirical(input))?;
    py.check_signals()?;
    Ok(result)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PairInput {
    projection: Projection,
    selection: Selection,
    draws: Vec<Vec<usize>>,
    queries: Vec<(usize, usize)>,
    work: u64,
    bytes: u64,
}

#[derive(Serialize)]
struct PairOutput {
    origin: &'static str,
    publishable: bool,
    abstain: bool,
    tails: Vec<(f64, f64)>,
    work: u64,
    bytes: u64,
}

fn condition(input: PairInput) -> PyResult<String> {
    use li_inference::population::general::subset::condition::{
        Observation, integrate,
    };
    let p = Observation {
        projection: &input.projection,
        selection: input.selection,
        draws: &input.draws,
        queries: &input.queries,
        work: input.work,
        bytes: input.bytes,
    };
    let polls = Cell::new(0u32);
    let series = integrate(&p, || {
        polls.set(polls.get().wrapping_add(1));
        !polls.get().is_multiple_of(256) ||
            Python::attach(|py| py.check_signals().is_ok())
    })
    .map_err(|_| value_error(INVALID))?;
    let result = PairOutput {
        origin: "private_pair_condition_v1",
        publishable: false,
        abstain: true,
        tails: series.tails,
        work: series.work,
        bytes: series.bytes,
    };
    wire::encode_bounded(&result, 32 * 1024 * 1024)
        .map_err(|_| value_error(INVALID))
}

/// Integrate both assignments for each private draw and query, in that
/// order. The caller must fence data access, sample provenance and reuse.
#[pyfunction]
pub(crate) fn general_pair_condition_v1(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    py.check_signals()?;
    let raw = text(request)?;
    if !raw.trim_start().starts_with('{') {
        return Err(value_error(INVALID));
    }
    let input: PairInput = decode(raw)?;
    py.check_signals()?;
    let result = py.detach(move || condition(input))?;
    py.check_signals()?;
    Ok(result)
}
