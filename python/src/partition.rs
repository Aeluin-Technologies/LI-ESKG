//! Read-only discovery and bounded review over already authorized energies.
//! Neither function can write to a journal, allocate or materialize
//! identities.
use li_core::partition::Selection;
use li_inference::partitions::review::{Loss, review};
use li_inference::partitions::{Problem, Search, Status};
use li_inference::registry::{Registered, infer};
use pyo3::prelude::*;
use serde::Deserialize;
use serde_json::json;

use crate::errors::value_error;

/// Return versioned descriptors. No example value becomes an implicit choice.
#[pyfunction]
pub fn partition_registry() -> PyResult<String> {
    li_core::partition::catalog()
        .map(|value| value.to_string())
        .map_err(value_error)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    selection: Selection,
    n: usize,
    pairs: Vec<(usize, usize, f64)>,
    defer: f64,
    merge_cost: u32,
}

/// Compare all supported actions on the very same exact law. Inputs are
/// prior-removed log energies. A recommendation never confers approval.
#[pyfunction]
pub fn partition_review(py: Python<'_>, request: &str) -> PyResult<String> {
    if request.len() > 4096 {
        return Err(value_error("review budget"));
    }
    let r: Request = serde_json::from_str(request)
        .map_err(|_| value_error("invalid review"))?;
    if !(2..=6).contains(&r.n) ||
        r.pairs.len() > 15 ||
        r.merge_cost == 0 ||
        !(0.0..=1.0).contains(&r.defer) ||
        r.pairs.iter().any(|&(i, j, _)| i >= j)
    {
        return Err(value_error("invalid review"));
    }
    py.detach(move || evaluate(r))
}

fn evaluate(r: Request) -> PyResult<String> {
    let law = Registered::new(r.selection, r.n).map_err(value_error)?;
    let positive = r
        .pairs
        .iter()
        .filter_map(|&(i, j, v)| (v > 0.).then_some((i, j)))
        .collect::<Vec<_>>();
    let problem = Problem {
        size: r.n,
        pairs: r.pairs,
        ..Problem::default()
    };
    let result =
        infer(&problem, &law, Search::Exact { work: 100_000 }, || true)
            .map_err(value_error)?;
    if result.status != Status::Exact {
        return Err(value_error("incomplete review"));
    }
    let mut decisions = serde_json::Map::new();
    let asymmetric = Loss::AsymmetricBinder {
        merge_cost: r.merge_cost,
    };
    for (name, loss) in [
        ("map", Loss::Map),
        ("binder", Loss::Binder),
        ("vi", Loss::Variation),
        ("correlation", Loss::Correlation),
        ("asymmetric", asymmetric),
    ] {
        let d =
            review(&result, loss, r.defer, &positive).map_err(value_error)?;
        let action = json!({
            "recommendation": d.recommendation,
            "minima": d.minima,
            "risk": d.risk,
            "forced": d.forced,
            "optional": d.optional,
            "unsupported": d.unsupported,
        });
        decisions.insert(name.into(), action);
    }
    let worlds = result
        .partitions
        .iter()
        .map(|p| (&p.labels, p.probability))
        .collect::<Vec<_>>();
    Ok(json!({
        "selection": r.selection,
        "marginals": result.marginals,
        "worlds": worlds,
        "work": result.work,
        "decisions": decisions,
        "merge_cost": r.merge_cost,
        "defer": r.defer,
    })
    .to_string())
}
