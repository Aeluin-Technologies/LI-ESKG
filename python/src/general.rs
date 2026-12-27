//! Private qualification bridge with no host capability or write path.
use std::cell::Cell;

use li_core::dependence::{Law, Scenario};
use li_core::partition::Selection;
use li_core::population::{Budget, Report};
use li_inference::population::general::decision::{
    Action, Posterior, compare,
};
use li_inference::population::general::{
    Method, Request, infer, log_evidence,
};
use pyo3::prelude::*;
use pyo3::types::PyString;
use serde::{Deserialize, Deserializer, Serialize};

use crate::dependence::{Projection, compile, decode, encode, text};
use crate::errors::value_error;

const INVALID: &str = "invalid research solve";
fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    d: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    #[serde(default, deserialize_with = "present")]
    projection: Option<Projection>,
    #[serde(default, deserialize_with = "present")]
    classes: Option<Vec<usize>>,
    #[serde(default, deserialize_with = "present")]
    scenarios: Option<Vec<Scenario>>,
    selection: Selection,
    method: String,
    budget: Budget,
    queries: Vec<(usize, usize)>,
    guides: Vec<(usize, usize)>,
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
    proposed_splits: usize,
    proposed_merges: usize,
    accepted_splits: usize,
    accepted_merges: usize,
}

fn solve(data: Input) -> PyResult<String> {
    let method = [
        Method::Exact,
        Method::Auxiliary,
        Method::Partial,
        Method::Collapsed,
        Method::UniformSplit,
        Method::GuidedSplit,
        Method::IndexedCollapsed,
    ]
    .into_iter()
    .find(|m| m.key() == data.method)
    .ok_or_else(|| value_error(INVALID))?;
    let (law, origin) = match (data.projection, data.classes, data.scenarios) {
        (Some(input), None, None) => {
            (compile(input).map_err(value_error)?, "typed_research")
        },
        (None, Some(classes), Some(scenarios)) => (
            Law::new(classes, scenarios).map_err(|_| value_error(INVALID))?,
            "unverified",
        ),
        _ => return Err(value_error(INVALID)),
    };
    let request = Request {
        method,
        selection: data.selection,
        budget: data.budget,
        queries: &data.queries,
        guides: &data.guides,
    };
    let polls = Cell::new(0u32);
    let result = infer(&law, &request, || {
        polls.set(polls.get().wrapping_add(1));
        !polls.get().is_multiple_of(256) ||
            Python::attach(|py| py.check_signals().is_ok())
    })
    .map_err(value_error)?;
    let log_evidence = (method == Method::Exact)
        .then(|| log_evidence(&law, data.selection, &result))
        .transpose()
        .map_err(value_error)?;
    let report = result.report;
    if !report.max_gap.is_finite() ||
        !law.total_offset().is_finite() ||
        !report
            .log_weights
            .iter()
            .chain(&report.probabilities)
            .chain(&report.complements)
            .chain(&result.masses)
            .all(|x| x.is_finite())
    {
        return Err(value_error(INVALID));
    }
    encode(&Output {
        origin,
        publishable: false,
        report,
        masses: result.masses,
        scenarios: result.scenarios,
        scenario_count: law.scenarios(),
        offset: law.total_offset(),
        log_evidence,
        proposed_splits: result.proposed_splits,
        proposed_merges: result.proposed_merges,
        accepted_splits: result.accepted_splits,
        accepted_merges: result.accepted_merges,
    })
}

/// Run a bounded research experiment on preauthorized inputs.
#[pyfunction]
pub(crate) fn general_infer(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    py.check_signals()?;
    let input = decode(text(request)?)?;
    let output = py.detach(move || solve(input))?;
    py.check_signals()?;
    Ok(output)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Assessment {
    // One four-digit hexadecimal word per u16 label, keeping bounded
    // panels inside the node and byte budgets even at 4,096 draws.
    labels: Vec<String>,
    masses: Vec<f64>,
    scores: Vec<f64>,
    exact: bool,
    merge_cost: f64,
    split_cost: f64,
}

#[derive(Serialize)]
struct Advice {
    name: &'static str,
    labels: Option<Vec<usize>>,
    ties: usize,
    risk: f64,
    publication: bool,
}

fn assess(data: Assessment) -> PyResult<String> {
    if data.labels.len() > 8192 ||
        data.labels.iter().any(|w| {
            w.len() > 4 * 864 ||
                !w.len().is_multiple_of(4) ||
                !w.bytes().all(|b| {
                    b.is_ascii_hexdigit() && !b.is_ascii_uppercase()
                })
        })
    {
        return Err(value_error(INVALID));
    }
    let worlds = data
        .labels
        .iter()
        .map(|world| {
            world
                .as_bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|part| {
                    std::str::from_utf8(part)
                        .ok()
                        .and_then(|x| usize::from_str_radix(x, 16).ok())
                        .ok_or_else(|| value_error(INVALID))
                })
                .collect::<PyResult<Vec<_>>>()
        })
        .collect::<PyResult<Vec<_>>>()?;
    let posterior = Posterior {
        worlds: &worlds,
        masses: &data.masses,
        scores: &data.scores,
        exact: data.exact,
    };
    let polls = Cell::new(0u32);
    let actions = compare(posterior, data.merge_cost, data.split_cost, || {
        polls.set(polls.get() + 1);
        !polls.get().is_multiple_of(16) ||
            Python::attach(|py| py.check_signals().is_ok())
    })
    .map_err(value_error)?;
    encode(
        &actions
            .into_iter()
            .map(
                |Action {
                     name,
                     labels,
                     ties,
                     risk,
                 }| Advice {
                    name,
                    labels,
                    ties,
                    risk,
                    publication: false,
                },
            )
            .collect::<Vec<_>>(),
    )
}

/// Score bounded advisory actions. Accepts no authorization or risk waiver.
#[pyfunction]
pub(crate) fn general_decide(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    py.check_signals()?;
    let input = decode(text(request)?)?;
    let output = py.detach(move || assess(input))?;
    py.check_signals()?;
    Ok(output)
}
