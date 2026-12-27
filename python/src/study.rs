//! L1 research interface. No host capabilities, persistence or publication.
use std::cell::Cell;

use li_core::partition::Selection;
use li_core::population::{Budget, Report};
use li_inference::population::general::study::{self, Observation, Prefixes};
use li_inference::population::general::{Method, Request};
use pyo3::prelude::*;
use pyo3::types::PyString;
use serde::{Deserialize, Serialize};

use crate::dependence::{Projection, decode, encode, text};
use crate::errors::value_error;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Corpus {
    training: Vec<Prefixes>,
    rows: Vec<Prefixes>,
}

#[derive(Deserialize)]
enum Input {
    LiteralUrnV1(Corpus),
    LiteralRedrawV1(Corpus),
    TrajectoryV2(Projection),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    law: Input,
    selection: Selection,
    method: String,
    budget: Budget,
    queries: Vec<(usize, usize)>,
    monitor: Vec<usize>,
}

#[derive(Serialize)]
struct Output {
    origin: &'static str,
    publishable: bool,
    #[serde(flatten)]
    report: Report,
    masses: Vec<f64>,
    scenarios: Vec<usize>,
    scenario_count: usize,
    offset: f64,
    log_evidence: Option<f64>,
    conditional: Vec<(f64, f64)>,
}

fn evaluate(input: Study) -> PyResult<String> {
    let model = match &input.law {
        Input::LiteralUrnV1(c) => {
            Observation::LiteralUrnV1(&c.training, &c.rows)
        },
        Input::LiteralRedrawV1(c) => {
            Observation::LiteralRedrawV1(&c.training, &c.rows)
        },
        Input::TrajectoryV2(p) => Observation::TrajectoryV2(p),
    };
    let request = Request {
        method: match input.method.as_str() {
            "collapsed" => Method::Collapsed,
            "exact" => Method::Exact,
            _ => return Err(value_error("invalid research method")),
        },
        selection: input.selection,
        budget: input.budget,
        queries: &input.queries,
        guides: &[],
    };
    let polls = Cell::new(0u32);
    let result = study::run(model, &request, &input.monitor, || {
        polls.set(polls.get().wrapping_add(1));
        !polls.get().is_multiple_of(256) ||
            Python::attach(|py| py.check_signals().is_ok())
    })
    .map_err(value_error)?;
    let run = result.run;
    let report = run.report;
    if !report.max_gap.is_finite() ||
        !result.offset.is_finite() ||
        !report
            .log_weights
            .iter()
            .chain(&report.probabilities)
            .chain(&report.complements)
            .chain(&run.masses)
            .all(|x| x.is_finite())
    {
        return Err(value_error("invalid study result"));
    }
    encode(&Output {
        origin: "private_study_v1",
        publishable: false,
        report,
        masses: run.masses,
        scenarios: run.scenarios,
        scenario_count: result.scenarios,
        offset: result.offset,
        log_evidence: result.evidence,
        conditional: result.conditional,
    })
}

/// Evaluate an authorized L1 roster with optional private conditional traces.
#[pyfunction]
pub(crate) fn general_study_v1(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    py.check_signals()?;
    let input = decode(text(request)?)?;
    let output = py.detach(move || evaluate(input))?;
    py.check_signals()?;
    Ok(output)
}
