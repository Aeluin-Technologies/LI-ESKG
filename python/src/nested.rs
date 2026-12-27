//! Confidential nested retention study. No caller-supplied authority.
use li_core::dependence::wire;
use li_core::partition::Selection;
use li_inference::finite::SolveError;
use li_inference::population::general::nested::{
    Cell, Problem, Resolution, Retention, infer, infer_at, infer_rates,
};
use pyo3::exceptions::PyKeyboardInterrupt;
use pyo3::prelude::*;
use pyo3::types::PyString;
use serde::{Deserialize, Serialize};

use crate::dependence::{decode, text};
use crate::errors::value_error;

const INVALID: &str = "invalid private nested request";

#[derive(Serialize)]
#[serde(untagged)]
enum Parameter {
    Preset(String),
    Explicit([f64; 2]),
}

// The standard JSON fast path can round a centroid by one ulp.
// Parse these two number tokens exactly without changing how any
// historical version reads its dictionary probabilities.
impl<'de> Deserialize<'de> for Parameter {
    fn deserialize<D: serde::Deserializer<'de>>(
        decoder: D,
    ) -> Result<Self, D::Error> {
        use serde::de::Error;
        use serde_json::value::RawValue;

        let raw = <&RawValue>::deserialize(decoder)?.get();
        if raw.starts_with('[') {
            let [u, v]: [&RawValue; 2] =
                serde_json::from_str(raw).map_err(D::Error::custom)?;
            let rate = |value: &RawValue| {
                value.get().parse::<f64>().map_err(D::Error::custom)
            };
            Ok(Self::Explicit([rate(u)?, rate(v)?]))
        } else {
            serde_json::from_str(raw)
                .map(Self::Preset)
                .map_err(D::Error::custom)
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    #[serde(deserialize_with = "crate::key::selection")]
    selection: Selection,
    cell: Parameter,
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
    cell: Parameter,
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

/// Evaluate one explicit retention vector without accepting any caller
/// weight, training membership on U, or structural resolution claim.
#[pyfunction]
pub(crate) fn general_nested_v3(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    run(py, request, Version::Explicit)
}

#[derive(Clone, Copy)]
enum Version {
    Cell,
    Rates,
    Explicit,
}

enum Call {
    Cell(Cell),
    Rates(Cell),
    Explicit(Retention),
}

impl Input {
    fn problem<C>(&self, cell: C) -> Problem<'_, C> {
        Problem {
            selection: self.selection,
            cell,
            training: &self.training,
            labels: &self.labels,
            train_sources: &self.train_sources,
            observed: &self.observed,
            sources: &self.sources,
            parent: &self.parent,
            fine: &self.fine,
            coarse: &self.coarse,
            work: self.work,
            bytes: self.bytes,
        }
    }

    fn call(&self, version: Version) -> PyResult<Call> {
        match (&self.cell, version) {
            (Parameter::Explicit(pair), Version::Explicit) => {
                Retention::new(*pair)
                    .map(Call::Explicit)
                    .map_err(|_| value_error(INVALID))
            },
            (Parameter::Preset(name), Version::Cell | Version::Rates) => {
                let cell = match name.as_str() {
                    "joint" => Cell::Joint,
                    "equal" => Cell::Equal,
                    "partial" => Cell::Partial,
                    "low_low" => Cell::LowLow,
                    "low_high" => Cell::LowHigh,
                    "high_low" => Cell::HighLow,
                    "high_high" => Cell::HighHigh,
                    _ => return Err(value_error(INVALID)),
                };

                Ok(if matches!(version, Version::Cell) {
                    Call::Cell(cell)
                } else {
                    Call::Rates(cell)
                })
            },
            _ => Err(value_error(INVALID)),
        }
    }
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
    let call = data.call(version)?;
    py.check_signals()?;
    let (result, resolution) = py
        .detach(|| {
            let ticks = std::cell::Cell::new(0u64);
            let live = || {
                let next = ticks.get() + 1;
                ticks.set(next);
                !next.is_multiple_of(16) ||
                    Python::attach(|py| py.check_signals().is_ok())
            };
            match call {
                Call::Explicit(cell) => infer_at(&data.problem(cell), live)
                    .map(|estimate| (estimate, None)),
                Call::Cell(cell) => infer(&data.problem(cell), live)
                    .map(|estimate| (estimate, None)),
                Call::Rates(cell) => infer_rates(&data.problem(cell), live)
                    .map(|(estimate, design)| {
                        let stages = [
                            design.training,
                            design.prediction,
                            design.combined,
                        ];
                        (estimate, Some(stages.map(name)))
                    }),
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
            Version::Explicit => "private_nested_v3",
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
