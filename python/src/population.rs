//! Bounded statistical experiment on a preauthorized projection.
//! This adapter cannot open a journal, approve a draft or export identities.
use li_core::partition::Selection;
use li_core::population::Budget;
use li_inference::population::sample;
use pyo3::prelude::*;
use serde::Deserialize;

use crate::errors::value_error;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    selection: Selection,
    n: usize,
    background: f64,
    edges: Vec<(usize, usize, f64)>,
    queries: Vec<(usize, usize)>,
    budget: Budget,
}

/// Produce bounded joint draws and conditional estimates for requested pairs.
#[pyfunction]
pub fn population_sample(py: Python<'_>, request: &str) -> PyResult<String> {
    if request.len() > 32 * 1024 * 1024 {
        return Err(value_error("population request limit"));
    }
    let r: Request = serde_json::from_str(request)
        .map_err(|_| value_error("invalid population request"))?;
    py.detach(move || {
        let report = sample(
            r.selection,
            r.n,
            r.background,
            &r.edges,
            &r.queries,
            r.budget,
            || true,
        )
        .map_err(value_error)?;
        if !report.valid(r.n, r.queries.len(), r.budget) {
            return Err(value_error("invalid sample"));
        }
        serde_json::to_string(&report).map_err(value_error)
    })
}
