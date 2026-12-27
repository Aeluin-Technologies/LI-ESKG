//! Public retrieval study with one synthetic tenant, no grant or promotion.

use li_core::scoped::{Generation, Issuer, Kind, Ref};
use li_core::{ProviderArtifact, ProviderId, SchemaId};
use li_factors::candidates::{
    CandidateLimits, Channel, IndexedReferences, Pair, Signal, collect,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyInt, PyTuple};

use crate::errors::value_error;

type Edges = Vec<(usize, usize, Vec<u64>)>;
type Costs = Vec<(u64, usize, u128)>;

fn digest(value: &Bound<'_, PyBytes>) -> PyResult<String> {
    let bytes: [u8; 32] = value
        .as_bytes()
        .try_into()
        .map_err(|_| value_error("digest"))?;
    if bytes == [0; 32] {
        return Err(value_error("digest"));
    }
    Ok(blake3::Hash::from(bytes).to_hex().to_string())
}

fn roster(
    pin: &Bound<'_, PyBytes>,
    revisions: &Bound<'_, PyTuple>,
) -> PyResult<(Generation, Vec<Ref>)> {
    if !(1..=512).contains(&revisions.len()) {
        return Err(value_error("row budget"));
    }
    let issuer = Issuer::new("public", "retrieval", "study", "v1")
        .map_err(value_error)?;
    let handle = |kind, key: &str, version: &str| {
        Ref::new("public-study", issuer.clone(), kind, key, version)
            .map_err(value_error)
    };
    let generation = Generation::new(
        handle(Kind::Scope, "public", "1")?,
        handle(Kind::Generation, "projection", &digest(pin)?)?,
    )
    .map_err(value_error)?;
    let observations = revisions
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let version = digest(item.cast_exact::<PyBytes>()?)?;
            handle(Kind::Observation, &i.to_string(), &version)
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok((generation, observations))
}

fn pairs(values: &Bound<'_, PyTuple>) -> PyResult<Vec<Pair>> {
    if values.len() > 65_536 {
        return Err(value_error("pair budget"));
    }
    values
        .iter()
        .map(|pair| {
            let pair = pair.cast_exact::<PyTuple>()?;
            if pair.len() != 2 {
                return Err(value_error("pair shape"));
            }
            let left = pair
                .get_item(0)?
                .cast_exact::<PyInt>()?
                .extract::<usize>()?;
            let right = pair
                .get_item(1)?
                .cast_exact::<PyInt>()?
                .extract::<usize>()?;
            Ok((left, right))
        })
        .collect()
}

fn keys(rows: &Bound<'_, PyTuple>, n: usize) -> PyResult<Vec<Vec<u64>>> {
    if rows.len() != n {
        return Err(value_error("row count"));
    }
    rows.iter()
        .map(|row| {
            let keys = row.cast_exact::<PyTuple>()?;
            if keys.len() > 512 {
                return Err(value_error("row budget"));
            }
            keys.iter()
                .map(|item| item.cast_exact::<PyInt>()?.extract::<u64>())
                .collect()
        })
        .collect()
}

/// Return direct edges, provider IDs and native work and nanosecond costs.
/// Only for immutable public benchmark projections. No labels or scores.
#[pyfunction]
pub fn retrieval(
    py: Python<'_>,
    pin: &Bound<'_, PyBytes>,
    revisions: &Bound<'_, PyTuple>,
    structured: &Bound<'_, PyTuple>,
    documents: &Bound<'_, PyTuple>,
    contexts: &Bound<'_, PyTuple>,
) -> PyResult<(Edges, Costs)> {
    retrieve(py, pin, revisions, structured, documents, contexts, false)
}

/// Inverted document/context postings. The five structured rules retain
/// their complete, unthresholded union. This profile is for public data.
#[pyfunction]
pub fn indexed_retrieval(
    py: Python<'_>,
    pin: &Bound<'_, PyBytes>,
    revisions: &Bound<'_, PyTuple>,
    structured: &Bound<'_, PyTuple>,
    documents: &Bound<'_, PyTuple>,
    contexts: &Bound<'_, PyTuple>,
) -> PyResult<(Edges, Costs)> {
    retrieve(py, pin, revisions, structured, documents, contexts, true)
}

fn retrieve(
    py: Python<'_>,
    pin: &Bound<'_, PyBytes>,
    revisions: &Bound<'_, PyTuple>,
    structured: &Bound<'_, PyTuple>,
    documents: &Bound<'_, PyTuple>,
    contexts: &Bound<'_, PyTuple>,
    indexed: bool,
) -> PyResult<(Edges, Costs)> {
    let (generation, rows) = roster(pin, revisions)?;
    let structured = pairs(structured)?;
    let documents = keys(documents, rows.len())?;
    let contexts = keys(contexts, rows.len())?;
    py.detach(move || {
        let doc = IndexedReferences::Document(&documents);
        let ctx = IndexedReferences::Context(&contexts);
        let channels = [
            (11, Signal::Structured(&structured)),
            (
                21,
                if indexed {
                    Signal::External(&doc)
                } else {
                    Signal::Document(&documents)
                },
            ),
            (
                31,
                if indexed {
                    Signal::External(&ctx)
                } else {
                    Signal::Contextual(&contexts)
                },
            ),
        ]
        .map(|(id, signal)| Channel {
            generation: &generation,
            observations: &rows,
            artifact: ProviderArtifact {
                provider: ProviderId(id),
                schema: SchemaId(1),
                model_version: if id == 11 {
                    12
                } else if indexed {
                    2
                } else {
                    1
                },
                calibration_id: if id == 11 { 13 } else { 1 },
            },
            signal,
        });
        let limits = CandidateLimits {
            observations: 512,
            work: 64_000_000,
            proposals: 330_000,
        };
        let graph = collect(&generation, &rows, &channels, limits, || true)
            .map_err(value_error)?;
        let edges: Edges = graph
            .pairs()
            .iter()
            .map(|(&(a, b), ids)| (a, b, ids.iter().map(|id| id.0).collect()))
            .collect();
        let costs: Costs = graph
            .providers()
            .iter()
            .map(|(id, (_, cost))| (id.0, cost.work, cost.elapsed.as_nanos()))
            .collect();
        Ok((edges, costs))
    })
}

type OrderedResult = (Vec<usize>, f64, Vec<(usize, usize, f64)>);

/// Score a public ordered panel. Reject malformed input before copying it.
/// This benchmark entry point has no authority, publication or write port.
#[pyfunction]
pub fn ordered_panel(
    py: Python<'_>,
    rows: &Bound<'_, PyTuple>,
) -> PyResult<OrderedResult> {
    use li_inference::registry::{Compact, InferenceBackend, ordered};
    use pyo3::types::PyFloat;

    if !(1..=512).contains(&rows.len()) {
        return Err(value_error("panel size"));
    }
    let weights = rows
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let values = row.cast_exact::<PyTuple>()?;
            if values.len() != i {
                return Err(value_error("panel shape"));
            }
            values
                .iter()
                .map(|v| v.cast_exact::<PyFloat>()?.extract::<f64>())
                .collect::<PyResult<Vec<_>>>()
        })
        .collect::<PyResult<Vec<_>>>()?;
    py.detach(move || {
        let law = ordered(weights).map_err(value_error)?;
        let labels = law.greedy().map_err(value_error)?;
        let log_mass = law.log_mass(&labels).map_err(value_error)?;
        let marginal =
            Compact.run(&law, &(), &|| true).map_err(value_error)?;
        Ok((labels, log_mass, marginal))
    })
}
