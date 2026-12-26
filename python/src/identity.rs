//! Synchronous entry point inside a host-serialized authority lease.

mod host;
mod manifest;

use li_factors::admission::AdmissionError;
use li_runtime::identity::{Batch, Link, resolve};
use li_storage::ledger::proposals::{Decision, ProposalJournal};
use pyo3::prelude::*;
use pyo3::types::PyBool;

use self::host::Host;
use self::manifest::Manifest;
use crate::errors::ResolutionError;

type Predictions = (f64, [u8; 32], Vec<(usize, usize, String, f64, f64)>);
type Joint = Vec<(Vec<usize>, f64)>;
type Marginals = Vec<(usize, usize, f64)>;
type Answer = (u64, bool, String, String, Joint, Marginals);

fn refused() -> PyErr {
    ResolutionError::new_err("identity refused")
}

/// The caller must fence the entire operation and bind the model, source
/// roots and projection to verified immutable references before entry.
#[pyfunction]
pub(crate) fn resolve_identity(
    spec: &str,
    owner: &Bound<'_, PyAny>,
    deliver: bool,
    resume: bool,
) -> PyResult<Answer> {
    if spec.len() > 262_144 {
        return Err(refused());
    }
    let q = serde_json::from_str::<Manifest>(spec)
        .map_err(|_| refused())?
        .admit(blake3::hash(spec.as_bytes()).to_hex().as_str())
        .map_err(|_| refused())?;
    let host = Host(owner);
    let mut journal = ProposalJournal::open(
        &host,
        q.projection.generation.scope().clone(),
        &host,
    )
    .map_err(|_| refused())?;
    let provider =
        *q.projection.providers.keys().next().ok_or_else(refused)?;
    let question = q.question.clone();
    let operation = q.operation.clone();
    let at = q.valid.0;
    let extract = || {
        let (prior, projection_digest, pairs): Predictions = owner
            .call_method0("predict")
            .and_then(|v| v.extract())
            .map_err(|_| AdmissionError::Provider)?;
        let links = pairs
            .into_iter()
            .map(|(left, right, rule, probability, log2_odds)| Link {
                left,
                right,
                rule,
                probability,
                log2_odds,
            })
            .collect();
        Ok(Batch {
            provider,
            prior,
            projection_digest,
            links,
            additional: vec![],
        })
    };
    let result = if resume {
        let (version, stored) =
            journal.operation(&operation).map_err(|_| refused())?;
        let (factor, _) = q
            .projection
            .declarations
            .first_key_value()
            .ok_or_else(refused)?;
        if stored.question != q.question ||
            stored.generation != q.projection.generation ||
            !stored.basis.dependencies.contains(factor)
        {
            return Err(refused());
        }
        li_storage::CommitResult {
            version,
            replayed: true,
        }
    } else {
        resolve(&mut journal, q, extract, || true).map_err(|_| refused())?
    };
    let answer = journal
        .export(&question, at, result.version, |exchange| {
            let p = exchange.proposal;
            let decision = match p.decision {
                Decision::Accept(_) => "Accept",
                Decision::Abstain => "Abstain",
                Decision::Contest => "Contest",
                Decision::Hypothesis => "Hypothesis",
            };
            let joint = p
                .partitions
                .iter()
                .map(|part| (part.labels.clone(), part.probability))
                .collect();
            let json = host::encode(&exchange).ok_or_else(refused)?;
            Ok::<Answer, PyErr>((
                result.version.get(),
                result.replayed,
                json,
                decision.to_owned(),
                joint,
                p.marginals.clone(),
            ))
        })
        .map_err(|_| refused())?
        .ok_or_else(refused)??;
    if deliver {
        journal
            .reconcile(&operation, |p, slices| {
                let Some(timeline) = host::encode(slices) else {
                    return false;
                };
                owner
                    .call_method1("replace", (p.operation.key(), timeline))
                    .is_ok_and(|v| {
                        v.cast_exact::<PyBool>().is_ok_and(|b| b.is_true())
                    })
            })
            .map_err(|_| refused())?;
    }
    Ok(answer)
}
