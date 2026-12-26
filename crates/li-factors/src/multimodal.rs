//! One opt-in comparison of two permitted captures. Vision, text and time
//! are one joint likelihood term with one consumption of each origin.
//! The caller authenticates payload, extraction and calibration pins.
//! Perceptual and metadata equality alone cannot prove physical identity.

#![deny(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};

use li_core::scoped::{Generation, Ref};
use li_core::{ObservationEnvelope, ProviderArtifact, Timestamp};
use smallvec::smallvec;

use crate::admission::{
    AdmissionError, Budget, Domain, Emission, Gate, Model, Plan, Projection,
    ScopedProvider, Term, Value, admit,
};
use crate::{
    CandidateBuffer, FactorBuffer, FactorProvider, FactorTable,
    ProviderContext, ProviderError,
};

/// Normalized caption words. Missing text is represented by absence.
#[derive(Clone)]
pub struct Caption(BTreeSet<String>);

impl Caption {
    /// Accept at most 4,096 UTF-8 bytes with nonempty alphanumeric content.
    /// This profile applies Unicode lowercase but no locale-specific stemming.
    pub fn new(input: &str) -> Result<Self, AdmissionError> {
        if input.len() > 4096 {
            return Err(AdmissionError::Projection);
        }
        let words: BTreeSet<_> = input
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase)
            .collect();
        if words.is_empty() {
            return Err(AdmissionError::Projection);
        }
        Ok(Self(words))
    }

    fn agrees(&self, other: &Self) -> bool {
        let common = self.0.intersection(&other.0).count();
        3 * common >= self.0.len() + other.0.len()
    }
}

/// A single acquisition with three optional views of the same source.
/// The host binds both the payload and observed missingness to the revision.
#[derive(Clone)]
pub struct Capture {
    /// Immutable occurrence key.
    pub observation: Ref,
    /// Authorized selector resolving to a canonical source in the manifest.
    pub root: Ref,
    /// Ordered 8 by 8 luminance grid in a common layout.
    pub luma: Option<[u8; 64]>,
    /// Description or OCR, possibly derived from the image itself.
    pub caption: Option<Caption>,
    /// Phenomenon time in UTC. Omit unaligned clocks.
    pub utc: Option<Timestamp>,
}

fn signature(grid: &[u8; 64]) -> Option<u64> {
    let sum = grid.iter().map(|&v| u32::from(v)).sum::<u32>();
    let bits = grid.iter().fold(0u64, |acc, &v| {
        (acc << 1) | u64::from(u32::from(v) * 64 > sum)
    });
    (bits != 0).then_some(bits)
}

fn agreements([a, b]: &[Capture; 2]) -> [Option<bool>; 3] {
    let vision = a
        .luma
        .as_ref()
        .and_then(signature)
        .zip(b.luma.as_ref().and_then(signature))
        .map(|(x, y)| (x ^ y).count_ones() <= 6);
    let text = a
        .caption
        .as_ref()
        .zip(b.caption.as_ref())
        .map(|(x, y)| x.agrees(y));
    let time = a
        .utc
        .zip(b.utc)
        .map(|(x, y)| x.as_micros().abs_diff(y.as_micros()) <= 3_600_000_000);
    [vision, text, time]
}

/// Positive agreement histograms for co-referent and other pairs.
/// Index bits 1, 2 and 4 represent image, caption and UTC agreement.
/// Counts are normalized separately. They must be calibrated for the gate,
/// extraction profile and population. Missing channels are marginalized,
/// assuming ignorable missingness conditional on the supplied comparisons.
pub struct JointLaw {
    same: [u32; 8],
    other: [u32; 8],
}

impl JointLaw {
    /// Refuse zero cells. Any smoothing belongs to the reviewed calibration.
    pub fn new(
        same: [u32; 8],
        other: [u32; 8],
    ) -> Result<Self, AdmissionError> {
        if same.contains(&0) || other.contains(&0) {
            return Err(AdmissionError::Table);
        }
        Ok(Self { same, other })
    }

    fn log_ratio(&self, pair: &[Capture; 2]) -> f64 {
        let observed = agreements(pair);
        let mass = |counts: &[u32; 8]| {
            let mut selected = 0.0;
            let mut total = 0.0;
            for (bits, &count) in counts.iter().enumerate() {
                total += f64::from(count);
                if observed.iter().enumerate().all(|(i, event)| {
                    event.is_none_or(|value| value == (bits & (1 << i) != 0))
                }) {
                    selected += f64::from(count);
                }
            }
            selected / total
        };
        mass(&self.same).ln() - mass(&self.other).ln()
    }
}

/// Admit one symmetric pair under its declared provider and model revision.
/// All authorized aliases are proposed. Require Noise and either Birth or
/// Outside at each endpoint, including empty candidate sets. An incomplete
/// gate retains Outside and uses a neutral table because its hidden
/// allocations have no supplied joint law. A flat image is treated as missing.
///
/// # Errors
///
/// Refuses mismatched occurrence, role, root or statistical declarations,
/// incompatible gates, budget excess and cancellation. The trusted host
/// must verify the fitted law against the declared model and authorize the
/// complete source closure before calling this function.
pub fn admit_pair(
    projection: Projection,
    pair: [Capture; 2],
    law: JointLaw,
    budget: Budget,
    check: impl Fn() -> bool,
) -> Result<Model, AdmissionError> {
    if !check() {
        return Err(AdmissionError::Cancelled);
    }
    projection.validate()?;
    if projection.observations.len() != 2 ||
        !projection.relations.is_empty() ||
        projection.providers.len() != 1 ||
        projection.declarations.len() != 1
    {
        return Err(AdmissionError::Projection);
    }
    let (key, declaration) = projection
        .declarations
        .first_key_value()
        .ok_or(AdmissionError::Projection)?;
    let records = pair.iter().map(|c| &c.observation).collect::<BTreeSet<_>>();
    if declaration.term != Term::Ratio ||
        records.len() != 2 ||
        declaration.axes.len() != 2 ||
        !declaration.axes.iter().all(|r| records.contains(r))
    {
        return Err(AdmissionError::Projection);
    }
    let origins = pair
        .iter()
        .map(|c| {
            projection
                .origins
                .get(&c.root)
                .ok_or(AdmissionError::Lineage)
        })
        .collect::<Result<BTreeSet<_>, _>>()?;
    if origins != declaration.roots.iter().collect() {
        return Err(AdmissionError::Lineage);
    }
    let mut groups = BTreeMap::new();
    let mut remaining = budget.proposals;
    let mut unresolved = false;
    for o in &projection.observations {
        if !o.noise || !(o.birth || o.gate == Gate::WithOutside) {
            return Err(AdmissionError::Projection);
        }
        unresolved |= o.gate == Gate::WithOutside;
        remaining = remaining
            .checked_sub(o.aliases.len())
            .ok_or(AdmissionError::Budget)?;
        groups.insert(
            o.observation.clone(),
            o.aliases.keys().cloned().collect(),
        );
    }
    let artifact = projection
        .providers
        .get(&declaration.provider)
        .ok_or(AdmissionError::Projection)?
        .clone();
    let provider = PairProvider {
        artifact,
        generation: projection.generation.clone(),
        factor: key.clone(),
        axes: declaration.axes.clone(),
        groups,
        score: if unresolved {
            0.0
        } else {
            law.log_ratio(&pair)
        },
    };
    let callbacks = BTreeMap::from([(
        provider.artifact.provider,
        &provider as &dyn FactorProvider,
    )]);
    admit(projection, &callbacks, budget, check)
}

struct PairProvider {
    artifact: ProviderArtifact,
    generation: Generation,
    factor: Ref,
    axes: Vec<Ref>,
    groups: BTreeMap<Ref, Vec<Ref>>,
    score: f64,
}

impl FactorProvider for PairProvider {
    fn artifact(&self) -> ProviderArtifact {
        self.artifact.clone()
    }

    fn scoped(&self) -> Option<&dyn ScopedProvider> {
        Some(self)
    }

    fn generate_candidates(
        &self,
        _: &[ObservationEnvelope],
        _: ProviderContext,
        _: &mut CandidateBuffer,
    ) -> Result<(), ProviderError> {
        Err(ProviderError::Provider {
            provider: self.artifact.provider,
            code: 1,
        })
    }

    fn emit_factors(
        &self,
        _: &[ObservationEnvelope],
        _: &CandidateBuffer,
        _: ProviderContext,
        _: &mut FactorBuffer,
    ) -> Result<(), ProviderError> {
        Err(ProviderError::Provider {
            provider: self.artifact.provider,
            code: 1,
        })
    }
}

impl ScopedProvider for PairProvider {
    fn candidates(
        &self,
        generation: &Generation,
        observation: &Ref,
        remaining: usize,
    ) -> Result<Vec<Ref>, AdmissionError> {
        if generation != &self.generation {
            return Err(AdmissionError::Projection);
        }
        let group = self
            .groups
            .get(observation)
            .ok_or(AdmissionError::Projection)?;
        if group.len() > remaining {
            return Err(AdmissionError::Budget);
        }
        Ok(group.clone())
    }

    fn plan(
        &self,
        generation: &Generation,
        factor: &Ref,
        domains: &[Domain],
    ) -> Result<Plan, AdmissionError> {
        if generation != &self.generation || factor != &self.factor {
            return Err(AdmissionError::Projection);
        }
        let axes = self
            .axes
            .iter()
            .map(|r| {
                domains
                    .iter()
                    .find(|d| d.variable == *r)
                    .cloned()
                    .ok_or(AdmissionError::Table)
            })
            .collect::<Result<_, _>>()?;
        Ok(Plan {
            generation: generation.clone(),
            factor: factor.clone(),
            axes,
        })
    }

    fn emit(&self, plan: &Plan) -> Result<Emission, AdmissionError> {
        let [a, b] = plan.axes.as_slice() else {
            return Err(AdmissionError::Table);
        };
        let rows = u16::try_from(a.values.len())
            .map_err(|_| AdmissionError::Budget)?;
        let columns = u16::try_from(b.values.len())
            .map_err(|_| AdmissionError::Budget)?;
        let count = usize::from(rows)
            .checked_mul(usize::from(columns))
            .ok_or(AdmissionError::Budget)?;
        let mut logs = Vec::new();
        logs.try_reserve_exact(count)
            .map_err(|_| AdmissionError::Budget)?;
        for x in &a.values {
            for y in &b.values {
                let shared = x == y &&
                    matches!(x, Value::Birth(_) | Value::Existing(_));
                logs.push(if shared { self.score } else { 0.0 });
            }
        }
        let axes = if a.variable < b.variable {
            smallvec![0, 1]
        } else {
            smallvec![1, 0]
        };
        let table =
            FactorTable::new(axes, smallvec![rows, columns], logs, vec![])
                .map_err(|_| AdmissionError::Table)?;
        Ok(Emission {
            plan: plan.clone(),
            table,
            allowed: vec![true; count],
        })
    }
}
