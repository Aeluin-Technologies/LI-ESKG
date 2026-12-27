//! Confidential K1 count solver. The host must verify roster provenance,
//! training labels, the fitted dictionary and release authorization.
use li_core::dependence::wire;
use li_core::partition::{Prior, Profile, Selection};
use li_inference::finite::SolveError;
use li_inference::population::general::key::{Problem, Rate, infer};
use pyo3::exceptions::PyKeyboardInterrupt;
use pyo3::prelude::*;
use pyo3::types::PyString;
use serde::de::value::MapAccessDeserializer;
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Serialize};

use crate::dependence::{decode, text};
use crate::errors::value_error;

const INVALID: &str = "invalid private key request";

struct NamedSelection;

impl<'de> Visitor<'de> for NamedSelection {
    type Value = Selection;

    fn expecting(
        &self,
        fmt: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        fmt.write_str("named selection")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        map: A,
    ) -> Result<Selection, A::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            profile: String,
            prior: Prior,
        }
        let fields = Fields::deserialize(MapAccessDeserializer::new(map))?;
        if fields.profile != "standard_entity_resolution" {
            return Err(serde::de::Error::custom(INVALID));
        }
        Ok(Selection {
            profile: Profile::StandardEntityResolution,
            prior: fields.prior,
        })
    }
}
pub(crate) fn selection<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Selection, D::Error> {
    d.deserialize_map(NamedSelection)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    #[serde(deserialize_with = "selection")]
    selection: Selection,
    rate: String,
    training: Vec<usize>,
    labels: Vec<usize>,
    observed: Vec<usize>,
    masses: Vec<f64>,
    work: u64,
    bytes: u64,
}

#[derive(Serialize)]
struct Output {
    origin: &'static str,
    publishable: bool,
    abstain: bool,
    groups: Vec<usize>,
    tails: Vec<(usize, usize, f64, f64)>,
    training: [f64; 3],
    prediction: [f64; 3],
    dropped: [u64; 3],
    work: u64,
    bytes: u64,
}

/// Exact group-pair marginal tails. A result grants no receipt or publication
/// rights.
#[pyfunction]
pub(crate) fn general_key_v1(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    py.check_signals()?;
    let raw = text(request).map_err(|_| value_error(INVALID))?;
    if !raw.trim_start().starts_with('{') {
        return Err(value_error(INVALID));
    }
    let data: Input = decode(raw).map_err(|_| value_error(INVALID))?;
    let rate = match data.rate.as_str() {
        "fixed" => Rate::Fixed,
        "integrated" => Rate::Integrated,
        _ => return Err(value_error(INVALID)),
    };
    py.check_signals()?;
    let result = py
        .detach(move || {
            let p = Problem {
                selection: data.selection,
                rate,
                training: &data.training,
                labels: &data.labels,
                observed: &data.observed,
                masses: &data.masses,
                work: data.work,
                bytes: data.bytes,
            };
            let polls = std::cell::Cell::new(0u64);
            infer(&p, || {
                let next = polls.get() + 1;
                polls.set(next);
                !next.is_multiple_of(16) ||
                    Python::attach(|py| py.check_signals().is_ok())
            })
        })
        .map_err(|e| match e {
            SolveError::Cancelled => {
                PyKeyboardInterrupt::new_err("key inference cancelled")
            },
            SolveError::Numeric => value_error("key numerical failure"),
            _ => value_error(INVALID),
        })?;
    py.check_signals()?;
    let out = Output {
        origin: "private_key_v1",
        publishable: false,
        abstain: true,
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
