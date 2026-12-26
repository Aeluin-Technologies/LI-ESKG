//! Synchronous entry point inside a host-serialized authority lease.

mod host;
mod manifest;
mod signals;

use std::cell::OnceCell;

use li_core::partition::{ModelPin, Selection};
use li_factors::admission::AdmissionError;
use li_runtime::identity::{Batch, Link, resolve_profiled, resolve_union};
use li_storage::ledger::proposals::{Decision, ProposalJournal};
use pyo3::prelude::*;
use pyo3::types::PyBool;

use self::host::Host;
use self::manifest::Manifest;
use crate::errors::ResolutionError;

type WirePairs = Vec<(usize, usize, String, f64, f64)>;
type Predictions = (f64, [u8; 32], WirePairs);
fn decode(pairs: WirePairs) -> Vec<Link> {
    pairs
        .into_iter()
        .map(|(left, right, rule, probability, log2_odds)| Link {
            left,
            right,
            rule,
            probability,
            log2_odds,
        })
        .collect()
}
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
    let mut manifest =
        serde_json::from_str::<Manifest>(spec).map_err(|_| refused())?;
    let partition = manifest.partition;
    let strategies = std::mem::take(&mut manifest.strategies);
    let q = manifest
        .admit(blake3::hash(spec.as_bytes()).to_hex().as_str(), &strategies)
        .map_err(|_| refused())?;
    let host = Host(owner);
    let approval = if resume {
        Some(host.approved_publication().ok_or_else(refused)?)
    } else {
        None
    };
    let mut journal = ProposalJournal::open(
        &host,
        q.projection.generation.scope().clone(),
        &host,
    )
    .map_err(|_| refused())?;
    let provider = q
        .projection
        .declarations
        .values()
        .next()
        .ok_or_else(refused)?
        .provider;
    let generation = q.projection.generation.clone();
    let roster = q
        .projection
        .observations
        .iter()
        .map(|o| o.observation.clone())
        .collect::<Vec<_>>();
    let views = OnceCell::<Vec<signals::View>>::new();
    let question = q.question.clone();
    let operation = q.operation.clone();
    let at = q.valid.0;
    let extract = || {
        let (prior, projection_digest, pairs): Predictions = owner
            .call_method0("predict")
            .and_then(|v| v.extract())
            .map_err(|_| AdmissionError::Provider)?;
        let links = decode(pairs);
        let wire: String = owner
            .call_method0("features")
            .and_then(|v| v.extract())
            .map_err(|_| AdmissionError::Provider)?;
        if wire.len() > 4 << 20 {
            return Err(AdmissionError::Budget);
        }
        let data = serde_json::from_str::<Vec<signals::View>>(&wire)
            .map_err(|_| AdmissionError::Provider)?;
        if data.len() != strategies.len() {
            return Err(AdmissionError::Projection);
        }
        let inputs = views.get_or_init(|| data);
        let additional = strategies
            .iter()
            .zip(inputs)
            .map(|(s, v)| s.channel(&generation, &roster, v))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Batch {
            provider,
            prior,
            projection_digest,
            features_digest: (!strategies.is_empty())
                .then(|| *blake3::hash(wire.as_bytes()).as_bytes()),
            links,
            additional,
        })
    };
    let result = if let Some(expected) = approval {
        let (version, stored) =
            journal.operation(&operation).map_err(|_| refused())?;
        let (factor, declaration) = q
            .projection
            .declarations
            .first_key_value()
            .ok_or_else(refused)?;
        let selected = partition.unwrap_or_else(|| {
            Selection::legacy(q.constraints.log_block_weight)
        });
        let requested =
            ModelPin::new(selected, roster.len()).map_err(|_| refused())?;
        if stored.partition_model().map_err(|_| refused())? != Some(requested) ||
            stored.question != q.question ||
            stored.generation != q.projection.generation ||
            !stored.basis.dependencies.contains(factor) ||
            !stored.basis.dependencies.contains(&declaration.model)
        {
            return Err(refused());
        }
        // The plan fixes the requested inputs. The publication also binds
        // their realized projections, all alternatives and exact lineage.
        let body = host::encode(stored).ok_or_else(refused)?;
        if blake3::hash(body.as_bytes()) != expected {
            return Err(refused());
        }
        li_storage::CommitResult {
            version,
            replayed: true,
        }
    } else {
        let complete = |pairs: &[(usize, usize)]| {
            owner
                .call_method1("rescore", (pairs.to_vec(),))
                .and_then(|v| v.extract())
                .map(decode)
                .map_err(|_| AdmissionError::Provider)
        };
        match partition {
            Some(selected) => resolve_profiled(
                &mut journal,
                q,
                selected,
                extract,
                complete,
                || true,
            ),
            None => resolve_union(&mut journal, q, extract, complete, || true),
        }
        .map_err(|_| refused())?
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
