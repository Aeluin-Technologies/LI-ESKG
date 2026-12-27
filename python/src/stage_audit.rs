//! Private adapter for a verified comparability group. No cohort discovery,
//! identity evidence, authority grant or publication capability.

use li_core::dependence::wire;
use li_core::truth::calibration::{
    Calibration, Hyperstate, Stratum, calibrate,
};
use pyo3::prelude::*;
use pyo3::types::PyString;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::dependence::{decode, text};
use crate::errors::value_error;

const LIMIT: usize = 16 * 1024;
const INVALID: &str = "invalid private instrument audit";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    prior: Vec<Hyperstate>,
    group: Vec<Stratum>,
}

#[derive(Serialize)]
struct Output {
    origin: &'static str,
    abstain: bool,
    publishable: bool,
    #[serde(flatten)]
    fit: Calibration,
}

// Struct visitors can also accept positional sequences. Require named objects
// at each boundary, including the empty evidence payload for final reports.
fn named(obj: &Value) -> bool {
    let Some(prior) = obj.get("prior").and_then(Value::as_array) else {
        return false;
    };
    let Some(group) = obj.get("group").and_then(Value::as_array) else {
        return false;
    };
    prior.iter().all(|h| {
        h.get("stages")
            .and_then(Value::as_array)
            .is_some_and(|s| s.iter().all(Value::is_object))
    }) && group.iter().all(|s| {
        s.get("evidence")
            .and_then(Value::as_object)
            .is_some_and(|fields| {
                match fields.get("kind").and_then(Value::as_str) {
                    Some("reports_only") => fields.len() == 1,
                    Some("audited") => fields.len() == 7,
                    _ => false,
                }
            })
    })
}

/// Share uncertainty only across explicitly comparable, preauthorized audits.
/// The host independently verifies counts, shock status and cohort isolation.
#[pyfunction]
pub(crate) fn general_truth_calibrate_v1(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    py.check_signals()?;
    let raw = text(request)?;
    if raw.len() > LIMIT {
        return Err(value_error(INVALID));
    }
    let value: Value = decode(raw)?;
    if !named(&value) {
        return Err(value_error(INVALID));
    }
    let data: Request =
        serde_json::from_value(value).map_err(|_| value_error(INVALID))?;
    let out = py.detach(move || {
        let fit = calibrate(&data.prior, &data.group, || {
            Python::attach(|py| py.check_signals().is_ok())
        })
        .map_err(|_| value_error(INVALID))?;
        wire::encode_bounded(
            &Output {
                origin: "stage_audit_v1",
                abstain: true,
                publishable: false,
                fit,
            },
            LIMIT,
        )
        .map_err(|_| value_error(INVALID))
    })?;
    py.check_signals()?;
    Ok(out)
}
