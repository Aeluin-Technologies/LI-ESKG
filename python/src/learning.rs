//! Unprivileged adapter for U1. No persistence or trusted return route.

use std::cell::Cell;

use li_core::channels::Row;
use li_core::dependence::{Projection, wire};
use li_core::partition::Selection;
use li_core::population::Budget;
use li_inference::population::general::learning::{
    Panel, Review, learn_predict,
};
use li_inference::population::general::{Method, Request};
use pyo3::prelude::*;
use pyo3::types::PyString;
use serde::{Deserialize, Serialize};

use crate::dependence::{decode, text};
use crate::errors::value_error;

const INVALID: &str = "invalid or unavailable learning experiment";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    left: usize,
    right: usize,
    positive: bool,
    sensitivity_ppm: u32,
    false_positive_ppm: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Experiment {
    size: usize,
    reviews: Vec<Answer>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    projection: Projection,
    panels: Vec<Experiment>,
    forecast: Vec<Row>,
    selection: Selection,
    queries: Vec<(usize, usize)>,
    budget: Budget,
}

#[derive(Serialize)]
struct Output {
    origin: &'static str,
    publishable: bool,
    weights: Vec<f64>,
    log_evidence: Vec<f64>,
    training_log_mass: f64,
    prediction_log_mass: f64,
    worlds: Vec<Vec<usize>>,
    masses: Vec<f64>,
    probabilities: Vec<f64>,
    complements: Vec<f64>,
    work: u64,
    bytes: u64,
}

fn solve(input: Input) -> PyResult<String> {
    if input.panels.len() > 64 ||
        input.panels.iter().any(|p| p.reviews.len() > 28)
    {
        return Err(value_error(INVALID));
    }
    let panels = input
        .panels
        .into_iter()
        .map(|p| Panel {
            size: p.size,
            reviews: p
                .reviews
                .into_iter()
                .map(|a| Review {
                    left: a.left,
                    right: a.right,
                    positive: a.positive,
                    sensitivity_ppm: a.sensitivity_ppm,
                    false_positive_ppm: a.false_positive_ppm,
                })
                .collect(),
        })
        .collect::<Vec<_>>();
    let request = Request {
        selection: input.selection,
        method: Method::Exact,
        queries: &input.queries,
        guides: &[],
        budget: input.budget,
    };
    let polls = Cell::new(0u32);
    let result = learn_predict(
        input.projection,
        &panels,
        input.forecast,
        &request,
        || {
            polls.set(polls.get().wrapping_add(1));
            !polls.get().is_multiple_of(256) ||
                Python::attach(|py| py.check_signals().is_ok())
        },
    )
    .map_err(|_| value_error(INVALID))?;
    let report = result.run.report;
    let output = Output {
        origin: "private_learning_v1",
        publishable: false,
        weights: result.weights,
        log_evidence: result.log_evidence,
        training_log_mass: result.training_log_mass,
        prediction_log_mass: result.prediction_log_mass,
        worlds: report.worlds,
        masses: result.run.masses,
        probabilities: report.probabilities,
        complements: report.complements,
        work: report.work,
        bytes: report.bytes,
    };
    wire::encode_bounded(&output, 2 * 1024 * 1024)
        .map_err(|_| value_error(INVALID))
}

/// Exact private prediction from disjoint, preauthorized training rosters.
/// Inputs and results are confidential. No authorization is granted.
#[pyfunction]
pub(crate) fn general_learn_v1(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    py.check_signals()?;
    let input: Input = decode(text(request)?)?;
    let result = py.detach(move || solve(input))?;
    py.check_signals()?;
    Ok(result)
}
