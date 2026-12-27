//! Private adapter for a single authorized trajectory assessment.
use std::cell::Cell;

use li_core::dependence::{Law, Scenario};
use li_core::partition::Selection;
use li_core::population::{Budget, Report};
use li_core::truth::Projection;
use li_inference::population::general::truth::{
    Anchor, LogTails, Plan, analyze, analyze_reseating,
};
use pyo3::prelude::*;
use pyo3::types::PyString;
use serde::{Deserialize, Serialize};

use crate::dependence::{decode, encode, text};
use crate::errors::value_error;

const INVALID: &str = "invalid private trajectory assessment";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    row: usize,
    field: usize,
    earlier: i64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    projection: Projection,
    selection: Selection,
    budget: Budget,
    queries: Vec<(usize, usize)>,
    guides: Vec<(usize, usize)>,
    anchor: Query,
}

#[derive(Serialize)]
struct Field {
    log_states: Vec<f64>,
    membership: Vec<[f64; 2]>,
    multiple: [f64; 2],
    changed: [f64; 2],
    disagrees: Option<[f64; 2]>,
    observational_tie: bool,
}

#[derive(Serialize)]
struct Output {
    origin: &'static str,
    publishable: bool,
    abstain: bool,
    known_at: i64,
    method: &'static str,
    #[serde(flatten)]
    report: Report,
    masses: Vec<f64>,
    scenarios: Vec<usize>,
    scenario_count: usize,
    log_evidence: Option<f64>,
    anchor: Field,
    // Small matched-law controls only. Never accepted as a receipt.
    #[serde(skip_serializing_if = "Option::is_none")]
    reference: Option<Vec<Scenario>>,
}

fn tails(terms: LogTails) -> PyResult<[f64; 2]> {
    let values = terms.map(|x| x.map_or(0., f64::exp));
    let total = values.iter().sum::<f64>();
    if (total - 1.).abs() >= 1e-10 ||
        terms
            .iter()
            .zip(values)
            .any(|(x, p)| x.is_some() && !p.is_normal())
    {
        return Err(value_error(INVALID));
    }
    Ok(values.map(|p| p / total))
}

fn reference(law: &Law) -> PyResult<Vec<Scenario>> {
    (0..law.scenarios())
        .map(|t| {
            let weight = law
                .log_scenario(t)
                .ok_or_else(|| value_error(INVALID))?
                .exp();
            let prior = law
                .log_prior(t)
                .ok_or_else(|| value_error(INVALID))?
                .iter()
                .map(|x| x.exp())
                .collect();
            let log_mass = (0..law.size())
                .map(|i| {
                    law.row(t, i)
                        .map(<[f64]>::to_vec)
                        .ok_or_else(|| value_error(INVALID))
                })
                .collect::<PyResult<_>>()?;
            Ok(Scenario {
                weight,
                prior,
                log_mass,
            })
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Route {
    Automatic,
    Reseating,
}

fn run(data: Input, route: Route) -> PyResult<String> {
    let plan = Plan {
        selection: data.selection,
        budget: data.budget,
        queries: &data.queries,
        guides: &data.guides,
        anchor: Anchor {
            row: data.anchor.row,
            field: data.anchor.field,
            earlier: data.anchor.earlier,
        },
    };
    let polls = Cell::new(0u64);
    let live = || {
        polls.set(polls.get() + 1);
        !polls.get().is_multiple_of(256) ||
            Python::attach(|py| py.check_signals().is_ok())
    };
    let (origin, result) = match route {
        Route::Automatic => {
            ("set_trajectory_v1", analyze(&data.projection, &plan, live))
        },
        Route::Reseating => (
            "set_trajectory_reseat_v1",
            analyze_reseating(&data.projection, &plan, live),
        ),
    };
    let result = result.map_err(value_error)?;
    let v = result.posterior;
    let anchor = Field {
        log_states: v.log_states,
        membership: v
            .membership
            .into_iter()
            .map(tails)
            .collect::<PyResult<_>>()?,
        multiple: tails(v.multiple)?,
        changed: tails(v.changed)?,
        disagrees: v.disagrees.map(tails).transpose()?,
        observational_tie: v.observational_tie,
    };
    let mut report = result.run.report;
    report.work += result.diagnostic_work;
    report.bytes += result.diagnostic_bytes;
    encode(&Output {
        origin,
        publishable: false,
        abstain: true,
        known_at: data.projection.known_at,
        method: result.method.key(),
        report,
        masses: result.run.masses,
        scenarios: result.run.scenarios,
        scenario_count: result.law.scenarios(),
        log_evidence: result.evidence,
        anchor,
        reference: (result.law.size() <= 8)
            .then(|| reference(&result.law))
            .transpose()?,
    })
}

/// Infer partitions and the block trajectory for one private anchor.
/// All inputs and outputs, including emission controls, remain confidential.
#[pyfunction]
pub(crate) fn general_truth_v1(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    invoke(py, request, Route::Automatic)
}

/// Compare private posterior draws after integrating out the partition
/// during the history sweep. No receipt or publication is possible.
#[pyfunction]
pub(crate) fn general_truth_reseat_v1(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    invoke(py, request, Route::Reseating)
}

fn invoke(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
    route: Route,
) -> PyResult<String> {
    py.check_signals()?;
    let raw = text(request)?;
    if !raw.trim_start().starts_with('{') {
        return Err(value_error(INVALID));
    }
    let input = decode(raw)?;
    let result = py.detach(move || run(input, route))?;
    py.check_signals()?;
    Ok(result)
}
