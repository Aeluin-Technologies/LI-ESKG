//! Confidential F2 research path. No link, evidence or authority input.
mod partition;

use std::cell::Cell;

use li_core::dependence::wire;
use li_inference::finite::SolveError;
use li_inference::population::general::token::{
    Arm, Design, Problem, Report, Strength, channel, joint_channel,
};
pub(crate) use partition::general_token_partition_v1;
use pyo3::prelude::*;
use pyo3::types::PyString;
use serde::{Deserialize, Serialize};

use crate::dependence::{decode, text};
use crate::errors::value_error;

const INVALID: &str = "invalid or unavailable token channel";

enum Frame {
    All,
    Cross(Vec<u8>),
}

impl<'de> Deserialize<'de> for Frame {
    fn deserialize<D: serde::Deserializer<'de>>(
        input: D,
    ) -> Result<Self, D::Error> {
        struct DesignVisitor;

        impl<'de> serde::de::Visitor<'de> for DesignVisitor {
            type Value = Frame;

            fn expecting(
                &self,
                out: &mut std::fmt::Formatter<'_>,
            ) -> std::fmt::Result {
                out.write_str("a declared training design")
            }

            fn visit_str<E: serde::de::Error>(
                self,
                value: &str,
            ) -> Result<Frame, E> {
                match value {
                    "All" => Ok(Frame::All),
                    _ => Err(E::custom(INVALID)),
                }
            }

            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                mut map: M,
            ) -> Result<Frame, M::Error> {
                use serde::de::Error;
                if map.next_key::<String>()?.as_deref() != Some("Cross") {
                    return Err(M::Error::custom(INVALID));
                }
                let sources = map.next_value::<Vec<u8>>()?;
                if map.next_key::<String>()?.is_some() {
                    return Err(M::Error::custom(INVALID));
                }
                Ok(Frame::Cross(sources))
            }
        }
        input.deserialize_any(DesignVisitor)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    training: Vec<Report>,
    groups: Vec<usize>,
    design: Frame,
    rows: Vec<Report>,
    arm: String,
    work: u64,
    bytes: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FittedInput {
    training: Vec<Report>,
    groups: Vec<usize>,
    design: Frame,
    rows: Vec<Report>,
    strength: String,
    work: u64,
    bytes: u64,
}

#[derive(Serialize)]
struct Output {
    origin: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    strength: Option<&'static str>,
    abstain: bool,
    publishable: bool,
    log_root: f64,
    ratios: Vec<f64>,
    linked: usize,
    unlinked: usize,
    work: u64,
    bytes: u64,
}

fn solve(input: Input, strength: Option<Strength>) -> PyResult<String> {
    let problem = Problem {
        training: &input.training,
        groups: &input.groups,
        rows: &input.rows,
        design: match &input.design {
            Frame::All => Design::All,
            Frame::Cross(s) => Design::Cross(s),
        },
        arm: match input.arm.as_str() {
            "equality" => Arm::Equality,
            "overlap" => Arm::Overlap,
            "joint" => Arm::Joint,
            _ => return Err(value_error(INVALID)),
        },
        work: input.work,
        bytes: input.bytes,
    };
    let polls = Cell::new(0u32);
    let live = || {
        polls.set(polls.get().wrapping_add(1));
        !polls.get().is_multiple_of(256) ||
            Python::attach(|py| py.check_signals().is_ok())
    };
    let r = match strength {
        None => channel(&problem, live),
        Some(s) => joint_channel(&problem, s, live),
    }
    .map_err(|error| match (strength, error) {
        (Some(_), SolveError::Numeric) => {
            pyo3::exceptions::PyArithmeticError::new_err(INVALID)
        },
        _ => value_error(INVALID),
    })?;
    let output = Output {
        origin: if strength.is_some() {
            "private_token_strength_v1"
        } else {
            "private_token_v1"
        },
        strength: strength.map(|s| match s {
            Strength::Half => "half",
            Strength::Unit => "unit",
            Strength::ThreeHalves => "three_halves",
            Strength::Double => "double",
        }),
        abstain: true,
        publishable: false,
        log_root: r.log_root,
        ratios: r.ratios,
        linked: r.linked,
        unlinked: r.unlinked,
        work: r.work,
        bytes: r.bytes,
    };
    wire::encode_bounded(&output, 8 * 1024 * 1024)
        .map_err(|_| value_error(INVALID))
}

/// Evaluate preauthorized token projections without emitting a receipt.
/// Each directed ratio represents a mutually exclusive parent hypothesis.
#[pyfunction]
pub(crate) fn general_token_v1(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    py.check_signals()?;
    let raw = text(request)?;
    if !raw.trim_start().starts_with('{') {
        return Err(value_error(INVALID));
    }
    let input: Input = decode(raw)?;
    let result = py.detach(move || solve(input, None))?;
    py.check_signals()?;
    Ok(result)
}

fn parse_strength(tag: &str) -> PyResult<Strength> {
    match tag {
        "half" => Ok(Strength::Half),
        "unit" => Ok(Strength::Unit),
        "three_halves" => Ok(Strength::ThreeHalves),
        "double" => Ok(Strength::Double),
        _ => Err(value_error(INVALID)),
    }
}

/// Evaluate one fixed F3 strength on preauthorized reports without a receipt.
#[pyfunction]
pub(crate) fn general_token_strength_v1(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    py.check_signals()?;
    let raw = text(request)?;
    if !raw.trim_start().starts_with('{') {
        return Err(value_error(INVALID));
    }
    let data: FittedInput = decode(raw)?;
    let strength = parse_strength(&data.strength)?;
    let input = Input {
        training: data.training,
        groups: data.groups,
        design: data.design,
        rows: data.rows,
        arm: "joint".into(),
        work: data.work,
        bytes: data.bytes,
    };
    let result = py.detach(move || solve(input, Some(strength)))?;
    py.check_signals()?;
    Ok(result)
}
