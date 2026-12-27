//! Private I1 adapter. The trusted qualification host pins NumPy and must
//! fence imports, inputs, simulation output and all subsequent use.
use std::cell::Cell;

use li_core::dependence::{Projection, wire};
use li_core::partition::Selection;
use li_inference::finite::SolveError;
use li_inference::population::general::independent::{Problem, simulate};
use pyo3::exceptions::{PyException, PyKeyboardInterrupt};
use pyo3::prelude::*;
use pyo3::types::PyString;
use serde::{Deserialize, Serialize};

use crate::dependence::{decode, text};
use crate::errors::value_error;

const INVALID: &str = "invalid independent request";
const NUMERIC: &str = "independent numerical failure";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    projection: Projection,
    selection: Selection,
    queries: Vec<(usize, usize)>,
    seed: u64,
    draws: usize,
    attempts: usize,
    work: u64,
    bytes: u64,
}

#[derive(Serialize)]
struct Output {
    origin: &'static str,
    publishable: bool,
    abstain: bool,
    worlds: Vec<Vec<usize>>,
    scenarios: Vec<usize>,
    scenario_count: usize,
    log_weights: Vec<f64>,
    tails: Vec<(f64, f64)>,
    log_bound: f64,
    attempts: usize,
    generated: usize,
    work: u64,
    bytes: u64,
}

struct Variates {
    seed: u64,
    source: Option<Py<PyAny>>,
}
impl Variates {
    fn batch(
        &mut self,
        py: Python<'_>,
        shape: &[f64],
        size: usize,
    ) -> PyResult<Vec<f64>> {
        let source = match &self.source {
            Some(source) => source,
            None => {
                let rng = py
                    .import("numpy.random")?
                    .call_method1("default_rng", (self.seed,))?;
                self.source.insert(rng.unbind())
            },
        };
        let dims = (size, shape.len());
        let array = source
            .bind(py)
            .call_method1("standard_gamma", (shape.to_vec(), dims))?;
        if array.getattr("shape")?.extract::<(usize, usize)>()? != dims {
            return Err(value_error(NUMERIC));
        }
        array
            .call_method0("ravel")?
            .call_method0("tolist")?
            .extract()
    }
}

fn solve(input: Input) -> PyResult<String> {
    let p = Problem {
        projection: &input.projection,
        selection: input.selection,
        queries: &input.queries,
        seed: input.seed,
        draws: input.draws,
        attempts: input.attempts,
        work: input.work,
        bytes: input.bytes,
    };
    let mut variates = Variates {
        seed: input.seed,
        source: None,
    };
    let polls = Cell::new(0u32);
    let sample = simulate(
        &p,
        |shape, size| {
            Python::attach(|py| {
                py.check_signals().map_err(|_| SolveError::Cancelled)?;
                let result =
                    variates.batch(py, shape, size).map_err(|err| {
                        if err.is_instance_of::<PyException>(py) {
                            SolveError::Numeric
                        } else {
                            SolveError::Cancelled
                        }
                    })?;
                py.check_signals().map_err(|_| SolveError::Cancelled)?;
                Ok(result)
            })
        },
        || {
            polls.set(polls.get().wrapping_add(1));
            !polls.get().is_multiple_of(128) ||
                Python::attach(|py| py.check_signals().is_ok())
        },
    )
    .map_err(|e| match e {
        SolveError::Unresolved => {
            value_error("independent attempts exhausted")
        },
        SolveError::Numeric => value_error(NUMERIC),
        SolveError::Cancelled => {
            PyKeyboardInterrupt::new_err("independent simulation cancelled")
        },
        _ => value_error(INVALID),
    })?;
    let result = Output {
        origin: "private_independent_v1",
        publishable: false,
        abstain: true,
        worlds: sample.worlds,
        scenarios: sample.scenarios,
        scenario_count: input.projection.scenarios.len(),
        log_weights: sample.log_weights,
        tails: sample.tails,
        log_bound: sample.log_bound,
        attempts: sample.attempts,
        generated: sample.generated,
        work: sample.work,
        bytes: sample.bytes,
    };
    Python::attach(|py| py.check_signals())?;
    wire::encode_bounded(&result, 128 * 1024 * 1024)
        .map_err(|_| value_error(INVALID))
}

/// Draw private research partitions under an explicit zero-discount law.
/// Requires a trusted scientific host. No authority to publish or persist.
#[pyfunction]
pub(crate) fn general_independent_v1(
    py: Python<'_>,
    request: &Bound<'_, PyString>,
) -> PyResult<String> {
    py.check_signals()?;
    let raw = text(request).map_err(|_| value_error(INVALID))?;
    if !raw.trim_start().starts_with('{') {
        return Err(value_error(INVALID));
    }
    let input: Input = decode(raw).map_err(|_| value_error(INVALID))?;
    py.check_signals()?;
    let result = py.detach(move || solve(input))?;
    py.check_signals()?;
    Ok(result)
}
