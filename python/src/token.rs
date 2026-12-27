//! Confidential F2 research path. No link, evidence or authority input.
use std::cell::Cell;

use li_core::dependence::wire;
use li_inference::population::general::token::{
    Arm, Design, Problem, Report, channel,
};
use pyo3::prelude::*;
use pyo3::types::PyString;
use serde::{Deserialize, Serialize};

use crate::dependence::{decode, text};
use crate::errors::value_error;

const INVALID: &str = "invalid or unavailable token channel";

#[derive(Deserialize)]
enum Frame {
    All,
    Cross(Vec<u8>),
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Contrast {
    Equality,
    Overlap,
    Joint,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    training: Vec<Report>,
    groups: Vec<usize>,
    design: Frame,
    rows: Vec<Report>,
    arm: Contrast,
    work: u64,
    bytes: u64,
}

#[derive(Serialize)]
struct Output {
    origin: &'static str,
    abstain: bool,
    publishable: bool,
    log_root: f64,
    ratios: Vec<f64>,
    linked: usize,
    unlinked: usize,
    work: u64,
    bytes: u64,
}

fn solve(input: Input) -> PyResult<String> {
    let problem = Problem {
        training: &input.training,
        groups: &input.groups,
        rows: &input.rows,
        design: match &input.design {
            Frame::All => Design::All,
            Frame::Cross(s) => Design::Cross(s),
        },
        arm: match input.arm {
            Contrast::Equality => Arm::Equality,
            Contrast::Overlap => Arm::Overlap,
            Contrast::Joint => Arm::Joint,
        },
        work: input.work,
        bytes: input.bytes,
    };
    let polls = Cell::new(0u32);
    let r = channel(&problem, || {
        polls.set(polls.get().wrapping_add(1));
        !polls.get().is_multiple_of(256) ||
            Python::attach(|py| py.check_signals().is_ok())
    })
    .map_err(|_| value_error(INVALID))?;
    let output = Output {
        origin: "private_token_v1",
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
    let input: Input = decode(text(request)?)?;
    let result = py.detach(move || solve(input))?;
    py.check_signals()?;
    Ok(result)
}
