//! Bounded validation over host-attested in-memory predecessor lists.

use std::collections::{BTreeMap, BTreeSet};

use li_core::ProviderId;
use li_core::scoped::{Kind, Ref};

use super::{AdmissionError, Budget, Model, Projection, admit, live};
use crate::{FactorProvider, checks};

/// Validate complete ancestry before contacting a provider. The host must
/// authenticate the graph and projection together and fence publication.
/// See [Projection::validate_ancestry] for the required coverage.
///
/// # Errors
///
/// Rejects incomplete or conflicting lineage, exhausted work, cancellation
/// or any [admit] failure. No partial model escapes.
pub fn admit_with_ancestry(
    projection: Projection,
    parents: &BTreeMap<Ref, Vec<Ref>>,
    work: usize,
    providers: &BTreeMap<ProviderId, &dyn FactorProvider>,
    budget: Budget,
    check: impl Fn() -> bool,
) -> Result<Model, AdmissionError> {
    live(&check)?;
    projection.validate_ancestry(parents, work)?;
    admit(projection, providers, budget, check)
}

impl Projection {
    /// Require explicit lists for the bundle (including empty or losing
    /// selectors), observations, all root selectors and each declared model.
    /// The bundle and observations are controls. All measurements used by
    /// a factor, including those via its model, must be charged to that
    /// declaration. A label in the candidate domain is not evidence.
    ///
    /// The host attests complete, authorized lists, canonical source identity
    /// and truthful kinds, including prior identity summaries. Empty lists
    /// attest independent originals, fixed models or controls with no reads.
    /// Transformations are nonempty payloads. Identity-derived reads are
    /// conservatively refused at any revision, even in controls. Work pays
    /// for each start and every traversed edge, including repeated walks.
    /// As in [Self::validate], the host bounds input metadata separately.
    ///
    /// # Errors
    ///
    /// Returns [AdmissionError::Lineage] for missing, conflicting, cyclic,
    /// unused or unsupported ancestry and [AdmissionError::Budget] for a
    /// truncated traversal. Propagates [Self::validate] errors.
    pub fn validate_ancestry(
        &self,
        parents: &BTreeMap<Ref, Vec<Ref>>,
        work: usize,
    ) -> Result<(), AdmissionError> {
        self.validate()?;
        let mut graph = Graph {
            projection: self,
            parents,
            work,
            revisions: BTreeMap::new(),
        };
        graph.walk(self.generation.bundle(), None)?;
        for occurrence in &self.observations {
            graph.walk(&occurrence.observation, None)?;
        }
        for (root, original) in &self.origins {
            graph.walk(root, Some(&BTreeSet::from([original])))?;
        }
        for declaration in self.declarations.values() {
            let allowed = declaration
                .roots
                .iter()
                .map(|root| {
                    self.origins.get(root).ok_or(AdmissionError::Lineage)
                })
                .collect::<Result<BTreeSet<_>, _>>()?;
            graph.walk(&declaration.model, Some(&allowed))?;
        }
        if graph.revisions.len() != parents.len() {
            return Err(AdmissionError::Lineage);
        }
        Ok(())
    }
}

struct Graph<'a> {
    projection: &'a Projection,
    parents: &'a BTreeMap<Ref, Vec<Ref>>,
    work: usize,
    revisions: BTreeMap<(&'a li_core::scoped::Issuer, Kind, &'a str), &'a str>,
}

impl<'a> Graph<'a> {
    fn charge(&mut self, n: usize) -> Result<(), AdmissionError> {
        self.work = self.work.checked_sub(n).ok_or(AdmissionError::Budget)?;
        Ok(())
    }

    fn walk(
        &mut self,
        start: &'a Ref,
        allowed: Option<&BTreeSet<&Ref>>,
    ) -> Result<(), AdmissionError> {
        self.charge(1)?;
        let mut stack = vec![(start, false)];
        let mut active = BTreeSet::new();
        let mut done = BTreeSet::new();
        while let Some((node, exit)) = stack.pop() {
            if exit {
                active.remove(node);
                done.insert(node);
                continue;
            }
            if done.contains(node) {
                continue;
            }
            if !active.insert(node) ||
                node.tenant() != self.projection.generation.scope().tenant() ||
                self.revisions
                    .insert(
                        (node.issuer(), node.kind(), node.key()),
                        node.revision(),
                    )
                    .is_some_and(|old| old != node.revision())
            {
                return Err(AdmissionError::Lineage);
            }
            let inputs =
                self.parents.get(node).ok_or(AdmissionError::Lineage)?;
            self.charge(inputs.len())?;
            match node.kind() {
                Kind::Root => {
                    let original = self
                        .projection
                        .origins
                        .get(node)
                        .ok_or(AdmissionError::Lineage)?;
                    if (original == node) != inputs.is_empty() ||
                        allowed
                            .is_some_and(|roots| !roots.contains(original))
                    {
                        return Err(AdmissionError::Lineage);
                    }
                },
                Kind::Payload | Kind::Identity => {
                    let feedback = node.kind() == Kind::Identity;
                    if !checks::independent(false, feedback) ||
                        (!feedback && inputs.is_empty())
                    {
                        return Err(AdmissionError::Lineage);
                    }
                },
                Kind::Model | Kind::Generation | Kind::Observation
                    if node == start => {},
                _ => return Err(AdmissionError::Lineage),
            }
            stack.push((node, true));
            let mut seen = BTreeSet::new();
            for parent in inputs {
                if !seen.insert(parent) {
                    return Err(AdmissionError::Lineage);
                }
                stack.push((parent, false));
            }
        }
        Ok(())
    }
}
