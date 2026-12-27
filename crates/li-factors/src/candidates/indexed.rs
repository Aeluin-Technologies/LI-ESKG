//! Optional inverted index over one already authorized projection.
use std::collections::{BTreeMap, BTreeSet};

use super::{CandidateProvider, Contribution, Modality, Profile, Proposals};
use crate::admission::AdmissionError;

/// Version two suppresses supplemental keys occurring in more than 64
/// distinct observations. This is a retrieval heuristic, never a hard
/// partition constraint. Every row must contain increasing positive IDs.
/// At most 262,144 postings can be submitted per invocation.
pub enum IndexedReferences<'a> {
    /// Character fragments or other approved document references.
    Document(&'a [Vec<u64>]),
    /// Shared contextual identifiers within this authorized namespace.
    Context(&'a [Vec<u64>]),
}

impl CandidateProvider for IndexedReferences<'_> {
    fn profile(&self) -> Profile {
        Profile {
            modality: match self {
                Self::Document(_) => Modality::Document,
                Self::Context(_) => Modality::Contextual,
            },
            version: 2,
            admission: "shared reference with document frequency at most 64",
            contribution: Contribution::RetrievalOnly,
            limitation: "common references alone cannot nominate a pair",
        }
    }

    fn generate(
        &self,
        sink: &mut Proposals<'_>,
    ) -> Result<(), AdmissionError> {
        let (Self::Document(rows) | Self::Context(rows)) = self;
        if rows.len() != sink.len() {
            return Err(AdmissionError::Projection);
        }
        sink.charge(rows.len())?;
        let mut remaining = 262_144usize;
        let mut postings = BTreeMap::<u64, Vec<usize>>::new();
        for (i, row) in rows.iter().enumerate() {
            if row.len() > 512 {
                return Err(AdmissionError::Budget);
            }
            remaining = remaining
                .checked_sub(row.len())
                .ok_or(AdmissionError::Budget)?;
            sink.charge(row.len())?;
            if row.first() == Some(&0) || !row.is_sorted_by(|a, b| a < b) {
                return Err(AdmissionError::Projection);
            }
            for &key in row {
                postings.entry(key).or_default().push(i);
            }
        }
        // At most one roster of neighbors is live. Repeated witnesses
        // consume work but never vote twice or trigger duplicate offers.
        let mut neighbors = BTreeSet::new();
        for (i, row) in rows.iter().enumerate() {
            sink.charge(row.len())?;
            for key in row {
                let hits =
                    postings.get(key).ok_or(AdmissionError::Provider)?;
                if hits.len() <= 64 {
                    sink.charge(hits.len())?;
                    neighbors
                        .extend(hits.iter().copied().take_while(|&j| j < i));
                }
            }
            for &j in &neighbors {
                sink.offer(j, i)?;
            }
            neighbors.clear();
        }
        Ok(())
    }
}
