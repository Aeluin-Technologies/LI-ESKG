//! An isolated research projection. Neither provider scores nor publication
//! credentials are accepted on this route.
use li_core::likelihood::{Channel, EvidenceLaw, Observations};
use li_core::partition::Selection;
use li_core::population::Budget;
use li_inference::population::latent::{Method, experiment};
use pyo3::prelude::*;
use serde::Deserialize;

use crate::errors::value_error;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    law: EvidenceLaw,
    selection: Selection,
    channels: Vec<Channel>,
    sources: Vec<usize>,
    method: String,
    budget: Budget,
}

/// Run a bounded generative comparison on preauthorized data.
#[pyfunction]
pub fn latent_sample(py: Python<'_>, request: &str) -> PyResult<String> {
    if request.len() > 131072 {
        return Err(value_error("latent request limit"));
    }
    let r: Request = serde_json::from_str(request)
        .map_err(|_| value_error("invalid latent request"))?;
    let obs = Observations::new(r.sources, r.channels).map_err(value_error)?;
    if obs.law() != r.law {
        return Err(value_error("incompatible evidence law"));
    }
    let method = match r.method.as_str() {
        "auxiliary" => Method::Auxiliary,
        "partial" => Method::Partial,
        "collapsed" => Method::Collapsed,
        "uniform_split" => Method::UniformSplit,
        "guided_split" => Method::GuidedSplit,
        _ => return Err(value_error("unknown transition kernel")),
    };
    py.detach(move || {
        let run = experiment(r.selection, &obs, method, r.budget, || true)
            .map_err(value_error)?;
        serde_json::to_string(&(
            run.report,
            run.proposed_splits,
            run.proposed_merges,
            run.accepted_splits,
            run.accepted_merges,
        ))
        .map_err(value_error)
    })
}
