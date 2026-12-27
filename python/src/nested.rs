//! Confidential nested retention study. No caller-supplied authority.
use li_core::dependence::wire;
use li_core::partition::Selection;
use li_inference::finite::SolveError;
use li_inference::population::general::nested::{
    Cell, Problem, Resolution, infer, infer_rates,
};
use pyo3::exceptions::PyKeyboardInterrupt;
use pyo3::prelude::*;
use pyo3::types::PyString;
use serde::{Deserialize, Serialize};

use crate::dependence::{decode, text};
use crate::errors::value_error;

const INVALID: &str = "invalid private nested request";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    #[serde(deserialize_with = "crate::key::selection")]
    selection: Selection,
    cell: String,
    training: Vec<usize>,
    labels: Vec<usize>,
    train_sources: Vec<usize>,
    observed: Vec<usize>,
    sources: Vec<usize>,
    parent: Vec<usize>,
    fine: Vec<f64>,
    coarse: Vec<f64>,
    work: u64,
    bytes: u64,
}

#[derive(Serialize)]
struct Output {
    origin: &'static str,
    publishable: bool,
    abstain: bool,
    cell: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    resolution: Option<[&'static str; 3]>,
    groups: Vec<usize>,
    tails: Vec<(usize, usize, f64, f64)>,
    training: f64,
    prediction: f64,
    dropped: [u64; 3],
    work: u64,
    bytes: u64,
}

/// Sum one authorized rate cell. The host owns training provenance,
/// the common dictionary and the separate combination of cell evidences.
#[pyfunction]
pub(crate) fn general_nested_v1(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    run(py, request, Version::Cell)
}

/// Report source-rate resolution with one private four-cell estimate.
/// The design itself is confidential and grants no publishing authority.
#[pyfunction]
pub(crate) fn general_nested_v2(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    run(py, request, Version::Rates)
}

#[derive(Clone, Copy)]
enum Version {
    Cell,
    Rates,
}

fn name(status: Resolution) -> &'static str {
    match status {
        Resolution::None => "none",
        Resolution::SourceZero => "source_0",
        Resolution::SourceOne => "source_1",
        Resolution::Unordered => "unordered",
        Resolution::Ordered => "ordered",
    }
}

fn run(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
    version: Version,
) -> PyResult<String> {
    py.check_signals()?;
    let raw = text(request).map_err(|_| value_error(INVALID))?;
    if !raw.trim_start().starts_with('{') {
        return Err(value_error(INVALID));
    }
    let data: Input = decode(raw).map_err(|_| value_error(INVALID))?;
    let cell = match data.cell.as_str() {
        "joint" => Cell::Joint,
        "equal" => Cell::Equal,
        "partial" => Cell::Partial,
        "low_low" => Cell::LowLow,
        "low_high" => Cell::LowHigh,
        "high_low" => Cell::HighLow,
        "high_high" => Cell::HighHigh,
        _ => return Err(value_error(INVALID)),
    };
    py.check_signals()?;
    let (result, resolution) = py
        .detach(|| {
            let p = Problem {
                selection: data.selection,
                cell,
                training: &data.training,
                train_sources: &data.train_sources,
                labels: &data.labels,
                observed: &data.observed,
                sources: &data.sources,
                parent: &data.parent,
                fine: &data.fine,
                coarse: &data.coarse,
                work: data.work,
                bytes: data.bytes,
            };
            let ticks = std::cell::Cell::new(0u64);
            let live = || {
                let next = ticks.get() + 1;
                ticks.set(next);
                !next.is_multiple_of(16) ||
                    Python::attach(|py| py.check_signals().is_ok())
            };
            match version {
                Version::Cell => {
                    infer(&p, live).map(|estimate| (estimate, None))
                },
                Version::Rates => {
                    infer_rates(&p, live).map(|(estimate, design)| {
                        let stages = [
                            design.training,
                            design.prediction,
                            design.combined,
                        ];
                        (estimate, Some(stages.map(name)))
                    })
                },
            }
        })
        .map_err(|err| match err {
            SolveError::Cancelled => {
                PyKeyboardInterrupt::new_err("nested inference cancelled")
            },
            SolveError::Numeric => value_error("nested numerical failure"),
            _ => value_error(INVALID),
        })?;
    py.check_signals()?;
    let out = Output {
        origin: match version {
            Version::Cell => "private_nested_v1",
            Version::Rates => "private_nested_v2",
        },
        resolution,
        publishable: false,
        abstain: true,
        cell: data.cell,
        groups: result.groups,
        tails: result.tails,
        training: result.training,
        prediction: result.prediction,
        dropped: result.dropped,
        work: result.work,
        bytes: result.bytes,
    };
    let encoded = wire::encode_bounded(&out, 32 * 1024 * 1024)
        .map_err(|_| value_error(INVALID))?;
    py.check_signals()?;
    Ok(encoded)
}
