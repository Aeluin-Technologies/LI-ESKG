//! Unprivileged adapters for already authorized private research data.

pub(crate) use li_core::dependence::Projection;
use li_core::dependence::{Fit, Law, Training, wire};
use pyo3::prelude::*;
use pyo3::types::PyString;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::errors::value_error;

const INVALID: &str = "invalid or excessive research request";

pub(crate) fn text<'a>(request: &'a Bound<'_, PyString>) -> PyResult<&'a str> {
    if !request.is_exact_instance_of::<PyString>() ||
        request.len().map_err(|_| value_error(INVALID))? > wire::MAX_INPUT
    {
        return Err(value_error(INVALID));
    }
    let input = request.to_str().map_err(|_| value_error(INVALID))?;
    if input.len() > wire::MAX_INPUT {
        return Err(value_error(INVALID));
    }
    Ok(input)
}

pub(crate) fn decode<T: DeserializeOwned>(input: &str) -> PyResult<T> {
    wire::decode(input).map_err(|_| value_error(INVALID))
}

pub(crate) fn encode<T: Serialize>(output: &T) -> PyResult<String> {
    wire::encode(output)
        .map_err(|_| value_error("research output unavailable"))
}

pub(crate) fn compile(input: Projection) -> Result<Law, &'static str> {
    let mut ticks = 0u32;
    input
        .compile_checked(|| {
            ticks = ticks.wrapping_add(1);
            !ticks.is_multiple_of(256) ||
                Python::attach(|py| py.check_signals().is_ok())
        })
        .map_err(|_| INVALID)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    projection: Projection,
    groups: Vec<usize>,
    responses: Option<Vec<Vec<f64>>>,
    features: Vec<Vec<usize>>,
    betas: Vec<Vec<f64>>,
    penalty: f64,
}

#[derive(Serialize)]
struct Response {
    origin: &'static str,
    publishable: bool,
    #[serde(flatten)]
    fit: Fit,
}

/// Compute one bounded training update on preauthorized data. This research
/// result cannot be converted into a trusted receipt.
#[pyfunction]
pub(crate) fn general_fit(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    py.check_signals()?;
    let data: Request = decode(text(request)?)?;
    let training = Training {
        groups: data.groups,
        responses: data.responses,
        features: data.features,
        betas: data.betas,
        penalty: data.penalty,
    };
    let result = py.detach(move || {
        let mut ticks = 0u32;
        let fit = data
            .projection
            .fit_checked(&training, || {
                ticks = ticks.wrapping_add(1);
                !ticks.is_multiple_of(256) ||
                    Python::attach(|py| py.check_signals().is_ok())
            })
            .map_err(|_| value_error(INVALID))?;
        encode(&Response {
            origin: "typed_research",
            publishable: false,
            fit,
        })
    })?;
    py.check_signals()?;
    Ok(result)
}
