//! Partition priors share the existing constrained search, normalization
//! and decision layers. Unnormalized weights only compare worlds at one n.
//! Sealing keeps the beam bound valid for every admitted implementation.
#![deny(unsafe_code, missing_docs)]

use li_core::partition::{Prior, Properties, Selection};

use crate::finite::SolveError;
use crate::ordered::Law;
use crate::partitions::{self, Problem, Report, Search};

mod sealed {
    pub trait Checked {
        fn step(
            &self,
            prefix: &[usize],
            blocks: usize,
            next: usize,
        ) -> Result<f64, crate::finite::SolveError>;
    }
}

/// One frozen distribution over canonical partitions, independent of actions.
pub trait PartitionPrior: sealed::Checked {
    /// Attested family and update properties.
    fn properties(&self) -> Properties;
    /// Observations covered by this law.
    fn size(&self) -> usize;
    /// Log weight up to a common constant at this roster size.
    /// The ordered conditional implementation returns normalized log mass.
    fn log_weight(&self, labels: &[usize]) -> Result<f64, SolveError> {
        if labels.len() != self.size() {
            return Err(SolveError::Invalid);
        }
        let mut blocks = 0;
        let mut sum = 0.;
        for (i, &label) in labels.iter().enumerate() {
            if label > blocks {
                return Err(SolveError::Invalid);
            }
            sum += self.step(
                labels.get(..i).ok_or(SolveError::Invalid)?,
                blocks,
                label,
            )?;
            blocks += usize::from(label == blocks);
        }
        Ok(sum)
    }
}

/// A versioned exchangeable law with no access to provider scores.
pub struct Registered {
    selection: Selection,
    n: usize,
}

impl Registered {
    /// Log conditional weight of the suffix, or None when a new full prior
    /// is required. This authorizes no reuse of evidence or posterior mass.
    /// The caller must verify the observation prefix and its permissions.
    pub fn append_log_ratio(
        &self,
        previous: &Self,
        labels: &[usize],
    ) -> Result<Option<f64>, SolveError> {
        use sealed::Checked;
        if !self.properties().projective ||
            self.selection != previous.selection ||
            self.n <= previous.n
        {
            return Ok(None);
        }
        if labels.len() != self.n {
            return Err(SolveError::Invalid);
        }
        let mut blocks = 0;
        let mut delta = 0.;
        for (i, &label) in labels.iter().enumerate() {
            if label > blocks {
                return Err(SolveError::Invalid);
            }
            if i >= previous.n {
                delta += self.step(
                    labels.get(..i).ok_or(SolveError::Invalid)?,
                    blocks,
                    label,
                )?;
            }
            blocks += usize::from(label == blocks);
        }
        Ok(Some(delta))
    }

    /// Reject unimplemented profiles, invalid parameters and incompatible
    /// inputs.
    pub fn new(selection: Selection, n: usize) -> Result<Self, SolveError> {
        if !selection.valid() ||
            !(1..=256).contains(&n) ||
            matches!(selection.prior, Prior::Ordered | Prior::Block { .. })
        {
            return Err(SolveError::Invalid);
        }
        Ok(Self { selection, n })
    }
}

impl PartitionPrior for Registered {
    fn properties(&self) -> Properties {
        self.selection.prior.properties()
    }

    fn size(&self) -> usize {
        self.n
    }
}

fn ppm(x: u32) -> f64 {
    f64::from(x) / 1_000_000.0
}

impl sealed::Checked for Registered {
    fn step(
        &self,
        prefix: &[usize],
        blocks: usize,
        next: usize,
    ) -> Result<f64, SolveError> {
        let birth = blocks == next;
        let size = prefix.iter().filter(|&&b| b == next).count() as f64;
        let k = blocks as f64;
        let n = self.n as f64;
        let ep = |theta: f64, d: f64| {
            let weight = if birth { theta + k * d } else { size - d };
            weight / (theta + prefix.len() as f64)
        };
        // At fixed n the renewal law has weight k! product(s! g(s)).
        // Poisson counts replace k! by (rate*n)^k up to a global constant.
        let geometric = |count: f64, p: f64| {
            if birth {
                count * p
            } else {
                (size + 1.) * (1. - p)
            }
        };
        let ratio = match self.selection.prior {
            Prior::EwensPitman {
                theta_ppm,
                discount_ppm,
            } => ep(ppm(theta_ppm), ppm(discount_ppm)),
            Prior::MicroEp {
                lambda_ppm,
                discount_ppm,
            } => ep(ppm(lambda_ppm) * n, ppm(discount_ppm)),
            Prior::Esc { success_ppm } => geometric(k + 1., ppm(success_ppm)),
            Prior::Kolchin {
                rate_ppm,
                success_ppm,
            } => geometric(ppm(rate_ppm) * n, ppm(success_ppm)),
            _ => return Err(SolveError::Invalid),
        };
        Ok(ratio.ln())
    }
}

impl sealed::Checked for Law {
    fn step(
        &self,
        prefix: &[usize],
        blocks: usize,
        next: usize,
    ) -> Result<f64, SolveError> {
        self.conditional(prefix, blocks, next)
    }
}
impl PartitionPrior for Law {
    fn properties(&self) -> Properties {
        Prior::Ordered.properties()
    }

    fn size(&self) -> usize {
        self.roster_len()
    }

    fn log_weight(&self, labels: &[usize]) -> Result<f64, SolveError> {
        self.log_mass(labels)
    }
}

/// Compact ordered backend. Weights already contain the evidence.
pub fn ordered(weights: Vec<Vec<f64>>) -> Result<Law, SolveError> {
    Law::new(weights)
}

/// Apply the same evidence to a selected law using exact or beam search.
/// Do not multiply a conditional ordered law by evidence a second time.
/// Hard constraints can still condition it. A block reward is a distinct
/// historical prior and cannot be combined with any registered law.
pub fn infer(
    problem: &Problem,
    prior: &dyn PartitionPrior,
    search: Search,
    check: impl Fn() -> bool,
) -> Result<Report, SolveError> {
    search.run(prior, problem, &check)
}

/// A backend computes a distribution or a defined view of one.
/// Different representations must expose their own support limitations.
pub trait InferenceBackend<P: PartitionPrior + ?Sized> {
    /// Further evidence and constraints accepted by this backend.
    type Evidence: ?Sized;
    /// Joint or marginal result, never an identity action.
    type Output;
    /// Run under continuous authority or refuse without a partial result.
    fn run(
        &self,
        prior: &P,
        evidence: &Self::Evidence,
        live: &dyn Fn() -> bool,
    ) -> Result<Self::Output, SolveError>;
}

impl<'a> InferenceBackend<dyn PartitionPrior + 'a> for Search {
    type Evidence = Problem;
    type Output = Report;

    fn run(
        &self,
        prior: &(dyn PartitionPrior + 'a),
        problem: &Problem,
        live: &dyn Fn() -> bool,
    ) -> Result<Report, SolveError> {
        if prior.size() != problem.size ||
            problem.log_block_weight != 0. ||
            (prior.properties().order_sensitive &&
                (!problem.pairs.is_empty() ||
                    problem.patterns.iter().any(|p| {
                        matches!(p.effect, partitions::Effect::Energy(_))
                    })))
        {
            return Err(SolveError::Invalid);
        }
        partitions::solve_with(problem, *self, Some(prior), live)
    }
}

/// Exact marginal recurrence for the conditional ordered model only.
pub struct Compact;
impl InferenceBackend<Law> for Compact {
    type Evidence = ();
    type Output = Vec<(usize, usize, f64)>;

    fn run(
        &self,
        prior: &Law,
        _: &(),
        live: &dyn Fn() -> bool,
    ) -> Result<Self::Output, SolveError> {
        prior.marginals(live)
    }
}
