//! Read-only discovery and bounded review over already authorized energies.
//! Neither function can write to a journal, allocate or materialize
//! identities.
use li_core::partition::{Prior, Profile, Selection};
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
    use Profile::*;
    let profiles = [
        StandardEntityResolution,
        GeneralClustering,
        MultiFileLinkage,
        LongitudinalIdentity,
        CustomPartitionModel,
    ];
    let mut families = Vec::new();
    for prior in [
        Prior::EwensPitman {
            theta_ppm: 1,
            discount_ppm: 0,
        },
        Prior::MicroEp {
            lambda_ppm: 1,
            discount_ppm: 0,
        },
        Prior::Esc { success_ppm: 1 },
        Prior::Kolchin {
            rate_ppm: 1,
            success_ppm: 1,
        },
        Prior::Ordered,
        Prior::Block { bits: 0 },
    ] {
        let mut wire = serde_json::to_value(prior).map_err(value_error)?;
        let fields = wire
            .as_object_mut()
            .ok_or_else(|| value_error("registry"))?;
        let id = fields
            .remove("family")
            .ok_or_else(|| value_error("family"))?;
        let parameters = fields.keys().collect::<Vec<_>>();
        let supported = profiles
            .iter()
            .copied()
            .filter(|&profile| Selection { profile, prior }.valid())
            .collect::<Vec<_>>();
        let route = match prior {
            Prior::Ordered => "ordered_panel",
            Prior::Block { .. } => "legacy",
            _ => "experimental",
        };
        families.push(json!({"family":id,"parameters":parameters,"profiles":supported,"properties":prior.properties(),"route":route}));
    }
    Ok(json!({"version":1,"profiles":profiles,"default_profile":Profile::default(),"default_family":null,"families":families}).to_string())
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
    py.detach(move||{
        let law=Registered::new(r.selection,r.n).map_err(value_error)?;
        let positive=r.pairs.iter().filter_map(|&(i,j,v)|(v>0.).then_some((i,j))).collect::<Vec<_>>();
        let problem=Problem{size:r.n,pairs:r.pairs,..Problem::default()};
        let result=infer(&problem,&law,Search::Exact{work:100_000},||true).map_err(value_error)?;
        if result.status!=Status::Exact{return Err(value_error("incomplete review"))}
        let mut decisions=serde_json::Map::new();
        for (name,loss) in [("map",Loss::Map),("binder",Loss::Binder),("vi",Loss::Variation),("correlation",Loss::Correlation),("asymmetric",Loss::AsymmetricBinder{merge_cost:r.merge_cost})]{
            let d=review(&result,loss,r.defer,&positive).map_err(value_error)?;
            decisions.insert(name.into(),json!({"recommendation":d.recommendation,"minima":d.minima,"risk":d.risk,"forced":d.forced,"optional":d.optional,"unsupported":d.unsupported}));
        }
        let worlds=result.partitions.iter().map(|p|(&p.labels,p.probability)).collect::<Vec<_>>();
        Ok(json!({"selection":r.selection,"marginals":result.marginals,"worlds":worlds,"work":result.work,"decisions":decisions,"merge_cost":r.merge_cost,"defer":r.defer}).to_string())
    })
}
