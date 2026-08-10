//! Python exception types and Rust-to-Python error conversion.

use std::fmt::Display;

use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

create_exception!(licorne, QueueFullError, PyException);
create_exception!(licorne, ResolverClosedError, PyException);
create_exception!(licorne, ResolutionError, PyException);

/// Converts a rejected smart-constructor input into `ValueError`.
pub(crate) fn value_error(error: impl Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// Converts an internal runtime failure into `RuntimeError`.
pub(crate) fn runtime_error(error: impl Display) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}
