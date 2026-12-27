//! Confidential whole-partition scoring. Independent of trusted research
//! receipts.

use std::cell::Cell;

use li_core::dependence::wire;
use li_inference::finite::SolveError;
use li_inference::population::general::token::{
    Arm, Design, Problem, Report, partition_score,
};
use pyo3::prelude::*;
use pyo3::types::PyString;
use serde::{Deserialize, Serialize};

use super::{Frame, INVALID, parse_strength};
use crate::dependence::{decode, text};
use crate::errors::value_error;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    training: Vec<Report>,
    groups: Vec<usize>,
    design: Frame,
    rows: Vec<Report>,
    strength: String,
    partition: Vec<usize>,
    orders: Vec<Vec<usize>>,
    work: u64,
    bytes: u64,
}

#[derive(Serialize)]
struct Tail {
    lambda: f64,
    log_reports: f64,
    log_minor: f64,
    partition_is_minor: bool,
}

#[derive(Serialize)]
struct Score<'a> {
    origin: &'static str,
    abstain: bool,
    publishable: bool,
    strength: &'a str,
    n: usize,
    m: usize,
    log_root: f64,
    grid: [Tail; 4],
    linked: usize,
    unlinked: usize,
    bytes: u64,
    work: u64,
}

fn solve(input: Request) -> PyResult<String> {
    let strength = parse_strength(&input.strength)?;
    let p = Problem {
        training: &input.training,
        groups: &input.groups,
        rows: &input.rows,
        design: match &input.design {
            Frame::All => Design::All,
            Frame::Cross(s) => Design::Cross(s),
        },
        arm: Arm::Joint,
        work: input.work,
        bytes: input.bytes,
    };
    let polls = Cell::new(0u32);
    let r =
        partition_score(&p, strength, &input.partition, &input.orders, || {
            polls.set(polls.get().wrapping_add(1));
            !polls.get().is_multiple_of(256) ||
                Python::attach(|py| py.check_signals().is_ok())
        })
        .map_err(|error| match error {
            SolveError::Numeric => {
                pyo3::exceptions::PyArithmeticError::new_err(INVALID)
            },
            _ => value_error(INVALID),
        })?;
    let result = Score {
        origin: "private_token_partition_v1",
        abstain: true,
        publishable: false,
        strength: &input.strength,
        n: p.rows.len(),
        m: input.orders.len(),
        log_root: r.log_root,
        grid: r.grid.map(|x| Tail {
            lambda: x.lambda,
            log_reports: x.log_reports,
            log_minor: x.log_minor,
            partition_is_minor: x.partition_is_minor,
        }),
        linked: r.linked,
        unlinked: r.unlinked,
        bytes: r.bytes,
        work: r.work,
    };
    wire::encode_bounded(&result, 8192).map_err(|_| value_error(INVALID))
}

/// Score one complete authorized partition without returning individual
/// ratios.
#[pyfunction]
pub(crate) fn general_token_partition_v1(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    py.check_signals()?;
    let raw = text(request)?;
    if !raw.trim_start().starts_with('{') {
        return Err(value_error(INVALID));
    }
    let input: Request = decode(raw)?;
    let result = py.detach(move || solve(input))?;
    py.check_signals()?;
    Ok(result)
}
