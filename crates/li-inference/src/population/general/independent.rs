//! I1. Direct private simulation under a finite shared-scenario law.
//! See docs/general/IndependentProtocol.md for the Gamma envelope,
//! supported priors, loss of projectivity and numerical boundaries.

mod draw;
mod envelope;

use envelope::Plan;
use li_core::dependence::{ModelError, Projection};
use li_core::partition::Prior;
use li_core::population::PopulationPin;

use super::{
    Fallible, Invalid, Law, Numeric, Rates, Selection, SolveError, Stream, at,
    check, pairs, score,
};

/// A complete, already authorized roster. No candidate exclusion applies.
pub struct Problem<'a> {
    /// Typed data and finite support, including missingness.
    pub projection: &'a Projection,
    /// Explicit registered zero-discount law at the full size.
    pub selection: Selection,
    /// Sorted unique upper-triangle pairs.
    pub queries: &'a [(usize, usize)],
    /// Retained independent worlds.
    pub draws: usize,
    /// Maximum number of proposals including rejections.
    pub attempts: usize,
    /// Replay seed. The host also owns the independent Gamma generator.
    pub seed: u64,
    /// Solver work ceiling, excluding bounded compilation and transport.
    pub work: u64,
    /// Solver storage ceiling in bytes.
    pub bytes: u64,
}

/// Private statistics. No receipt, publication or decision rights.
pub struct Sample {
    /// Restricted growth strings, preserving order and repeats.
    pub worlds: Vec<Vec<usize>>,
    /// Shared scenario index for each world.
    pub scenarios: Vec<usize>,
    /// Centered, integrated target scores, distinct from sample weights.
    pub log_weights: Vec<f64>,
    /// Conditional link and separation, draw major then query major.
    pub tails: Vec<(f64, f64)>,
    /// Absolute log integral of the envelope, including prior normalization.
    pub log_bound: f64,
    /// Proposals consumed through the last success.
    pub attempts: usize,
    /// Generated proposals including unused batch entries.
    pub generated: usize,
    /// Worst-case work reservation.
    pub work: u64,
    /// Solver payload reservation.
    pub bytes: u64,
}

fn positive(v: f64) -> Fallible<f64> {
    (v.is_normal() && v > 0.).then_some(v).ok_or(Numeric)
}

fn sum(xs: impl Iterator<Item = f64>) -> f64 {
    let (mut value, mut carry) = (0., 0.);
    for x in xs {
        let y = x - carry;
        let next = value + y;
        carry = (next - value) - y;
        value = next;
    }
    value
}

fn unit(v: f64) -> Fallible<()> {
    ((v - 1.).abs() < 1e-10).then_some(()).ok_or(Numeric)
}

fn reserve(p: &Problem<'_>) -> Fallible<(f64, u64, u64)> {
    let n = p.projection.observations.rows.len();
    let t = p.projection.scenarios.len();
    let h = p.projection.states.len();
    let q = p.queries.len();
    let (d, a) = (p.draws, p.attempts);
    PopulationPin::new(p.selection, n).map_err(|_| Invalid)?;
    let theta = match p.selection.prior {
        Prior::EwensPitman {
            theta_ppm,
            discount_ppm: 0,
        } => f64::from(theta_ppm) / 1e6,
        Prior::MicroEp {
            lambda_ppm,
            discount_ppm: 0,
        } => f64::from(lambda_ppm) / 1e6 * n as f64,
        _ => return Err(Invalid),
    };
    if !(0.25..=100000.).contains(&theta) ||
        !(1..=16).contains(&h) ||
        p.projection.classes.len() != h ||
        !(1..=4).contains(&t) ||
        !(1..=66).contains(&q) ||
        !pairs(n, p.queries) ||
        !(1..=4096).contains(&d) ||
        !(d..=131072).contains(&a) ||
        p.projection.scenarios.iter().any(|s| s.prior.len() != h)
    {
        return Err(Invalid);
    }
    // All products below are bounded by the independent caps above.
    let [n, h, t, q, d, a] = [n, h, t, q, d, a].map(|v| v as u64);
    let work = 65536 +
        2048 * t * n * h +
        32 * a * (n * h + t * h + 64 * t) +
        128 * d * (t * n * h + n * h + q * h + 64 * n);
    let bytes = 2097152 +
        256 * t * n * h +
        4096 * t * h +
        16 * d * n +
        128 * d * (q + 1);
    if !(work..=1_000_000_000_000).contains(&p.work) ||
        !(bytes..=536870912).contains(&p.bytes)
    {
        return Err(SolveError::Budget);
    }
    Ok((theta, work, bytes))
}

/// Simulate independent worlds for qualification against the same target.
/// The trusted host supplies independent unit-rate Gamma draws with the
/// given shapes repeated in row-major order. It must protect the inputs,
/// generator, all private output and any subsequent use.
///
/// # Errors
/// Invalid inputs, cancellation, excess work, invalid samples and numerical
/// failures discard the entire run. Unresolved means attempt exhaustion.
pub fn simulate(
    p: &Problem<'_>,
    mut gamma: impl FnMut(&[f64], usize) -> Fallible<Vec<f64>>,
    live: impl Fn() -> bool,
) -> Fallible<Sample> {
    check(&live)?;
    let (theta, work, bytes) = reserve(p)?;
    let law = p.projection.compile_checked(&live).map_err(|e| match e {
        ModelError::Cancelled => SolveError::Cancelled,
        ModelError::Mass => Numeric,
        _ => Invalid,
    })?;
    check(&live)?;
    let plan = Plan::new(&law, theta, &live)?;
    let rates = Rates::new(p.selection.prior, law.size())?;
    let mut result = Sample {
        worlds: Vec::with_capacity(p.draws),
        scenarios: Vec::with_capacity(p.draws),
        log_weights: Vec::with_capacity(p.draws),
        tails: Vec::with_capacity(p.queries.len() * p.draws),
        log_bound: plan.log_bound,
        attempts: 0,
        generated: 0,
        work,
        bytes,
    };
    let mut rng = Stream(p.seed ^ 0x4931_5f55_4e49_464d);
    while result.generated < p.attempts {
        check(&live)?;
        let size = (p.attempts - result.generated).min(128);
        let batch = gamma(&plan.shapes, size)?;
        check(&live)?;
        if batch.len() != size * plan.shapes.len() ||
            batch.iter().any(|v| !v.is_normal() || *v <= 0.)
        {
            return Err(Numeric);
        }
        result.generated += size;
        for row in batch.chunks_exact(plan.shapes.len()) {
            check(&live)?;
            result.attempts += 1;
            let s = draw::choose(&plan.weights, &mut rng)?;
            let proposal = plan.components.get(s).ok_or(Invalid)?;
            let start = s * law.states();
            let values =
                row.get(start..start + law.states()).ok_or(Invalid)?;
            let Some(mass) = proposal.accept(values, &mut rng, &live)? else {
                continue;
            };
            let labels = proposal.seat(&mass, &mut rng, &live)?;
            for &(i, j) in p.queries {
                result.tails.push(proposal.pair(&mass, i, j)?);
            }
            check(&live)?;
            result.log_weights.push(score(&law, &labels, &rates)?);
            result.worlds.push(labels);
            result.scenarios.push(s);
            check(&live)?;
            if result.worlds.len() == p.draws {
                return Ok(result);
            }
        }
    }
    Err(SolveError::Unresolved)
}
