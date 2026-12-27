//! Exact Bayesian learning over independent, possibly unlabelled rosters.
//!
//! The application supplies complete, disjoint populations. Retrieval
//! components and fragments of a single population are not experiments.
//! See docs/general/LearningProtocol.md for the conditional independence
//! requirements of the review process.

use li_core::channels::Row;
use li_core::dependence::{ModelError, Projection};
use li_core::population::PopulationPin;

use super::{
    Fallible, Invalid, Law, Method, Numeric, Rates, Request, Run, SolveError,
    at, check, exact, infer, log_prior, pairs, reserve_shape,
};

/// One external measurement of a pair's co-reference, conditional on
/// independent selection and the true partition. Rates are known.
pub struct Review {
    /// Local lower endpoint.
    pub left: usize,
    /// Local upper endpoint.
    pub right: usize,
    /// Observed yes or no answer.
    pub positive: bool,
    /// Probability of yes given the same identity, in millionths.
    pub sensitivity_ppm: u32,
    /// Probability of yes given distinct identities, in millionths.
    pub false_positive_ppm: u32,
}

/// One complete training experiment in the supplied projection order.
pub struct Panel {
    /// Number of observations taken from the next contiguous span.
    pub size: usize,
    /// Sorted, distinct local pairs. An empty list means no supervision.
    pub reviews: Vec<Review>,
}

/// Private scientific output. No receipt or identity authority.
pub struct Prediction {
    /// Scenario posterior given only the training reports and reviews.
    pub weights: Vec<f64>,
    /// Training log probability per scenario, excluding its prior.
    pub log_evidence: Vec<f64>,
    /// Training log probability with the shared parameter integrated.
    pub training_log_mass: f64,
    /// Log probability of forecast reports conditional on training.
    pub prediction_log_mass: f64,
    /// Conditional prediction worlds and tails. Resource counters include
    /// the entire solver request including training.
    pub run: Run,
}

impl Panel {
    fn validate(&self) -> Fallible<()> {
        if !(2..=8).contains(&self.size) || self.reviews.len() > 28 {
            return Err(Invalid);
        }
        let mut previous = None;
        for r in &self.reviews {
            let pair = (r.left, r.right);
            if r.left >= r.right ||
                r.right >= self.size ||
                previous.is_some_and(|p| p >= pair) ||
                r.sensitivity_ppm > 1_000_000 ||
                r.false_positive_ppm >= r.sensitivity_ppm
            {
                return Err(Invalid);
            }
            previous = Some(pair);
        }
        Ok(())
    }

    fn review_mass(&self, world: &[usize]) -> Fallible<Option<f64>> {
        let mut log = 0.;
        for r in &self.reviews {
            let yes = if at(world, r.left)? == at(world, r.right)? {
                r.sensitivity_ppm
            } else {
                r.false_positive_ppm
            };
            let mass = if r.positive { yes } else { 1_000_000 - yes };
            if mass == 0 {
                return Ok(None);
            }
            log += (f64::from(mass) / 1_000_000.).ln();
        }
        Ok(Some(log))
    }
}

fn reserve(
    input: &Projection,
    panels: &[Panel],
    forecast: usize,
    req: &Request<'_>,
) -> Fallible<(u64, u64)> {
    let n = input.observations.rows.len();
    let h = input.classes.len() as u64;
    let t = input.scenarios.len() as u64;
    if !(1..=64).contains(&panels.len()) ||
        n > 512 ||
        !(2..=8).contains(&forecast) ||
        !(1..=4).contains(&t) ||
        !(1..=64).contains(&h) ||
        input.states.len() != input.classes.len() ||
        req.method != Method::Exact ||
        !req.guides.is_empty() ||
        !pairs(forecast, req.queries)
    {
        return Err(Invalid);
    }
    PopulationPin::new(req.selection, forecast).map_err(|_| Invalid)?;
    let documents = &input
        .scenarios
        .first()
        .ok_or(Invalid)?
        .channel_scenario
        .documents;
    if documents.len() > 4096 ||
        input
            .scenarios
            .iter()
            .any(|r| r.channel_scenario.documents != *documents)
    {
        return Err(Invalid);
    }
    let (work, bytes, worlds) = reserve_shape(forecast as u64, h, t, req)?;
    // All products below use bounded dimensions. Include the second
    // prediction prior pass, normalization scratch and training matrix.
    let mut work = work + worlds as u64 * (32 * forecast as u64 + 64);
    let bytes = bytes +
        64 * worlds as u64 +
        64 * n as u64 * h * t +
        512 * n as u64 +
        65536;
    let mut scratch = 0;
    let mut total = 0;
    for panel in panels {
        panel.validate()?;
        let size = panel.size as u64;
        total += panel.size;
        let subsets = 1u64 << size;
        let count = exact::count(panel.size)? as u64;
        // Include per-block duplicate detection over the whole training
        // roster. Reserve a full traversal even if reviews will conflict.
        let blocks = subsets * t * (n as u64 + 32 * size * h + 128);
        let visits = count *
            (128 + 32 * size * (t + 1) + 32 * panel.reviews.len() as u64);
        work = work
            .checked_add(blocks + visits)
            .ok_or(SolveError::Budget)?;
        scratch = scratch.max(32 * (t + 1) * (count + subsets));
    }
    if total != n {
        return Err(Invalid);
    }
    let bytes = bytes.checked_add(scratch).ok_or(SolveError::Budget)?;
    if work > req.budget.work || bytes > req.budget.bytes {
        return Err(SolveError::Budget);
    }
    Ok((work, bytes))
}

fn bounded(value: f64) -> Fallible<f64> {
    (value.abs() <= 8192.).then_some(value).ok_or(Numeric)
}

// A product of trajectory priors and centered emissions in any
// partition is bounded below by the product of the worst factors per
// row. Keep even the smallest conditional path representable before
// summing over trajectories. Review probabilities stay in log space.
fn check_range(law: &Law, start: usize, size: usize) -> Fallible<()> {
    for t in 0..law.scenarios() {
        let smallest = law
            .log_prior(t)
            .ok_or(Invalid)?
            .iter()
            .copied()
            .fold(0., f64::min);
        let mut lower = law.log_scenario(t).ok_or(Invalid)?;
        for i in start..start + size {
            let row = law.row(t, i).ok_or(Invalid)?;
            lower += smallest +
                (row.iter().copied().fold(0., f64::min) -
                    law.offset(i).ok_or(Invalid)?);
        }
        if lower < -680. {
            return Err(Numeric);
        }
    }
    Ok(())
}

fn blocks(
    law: &Law,
    start: usize,
    size: usize,
    t: usize,
    live: &impl Fn() -> bool,
) -> Fallible<Vec<f64>> {
    let mut lookup = vec![0.; 1usize << size];
    let mut members = Vec::with_capacity(size);
    for (mask, entry) in lookup.iter_mut().enumerate().skip(1) {
        check(live)?;
        members.clear();
        members.extend(
            (0..size)
                .filter(|i| (mask >> i) & 1 == 1)
                .map(|i| start + i),
        );
        *entry =
            bounded(law.centered_block(t, &members).map_err(|_| Numeric)?)?;
    }
    Ok(lookup)
}

fn update(
    law: &Law,
    panel: &Panel,
    start: usize,
    rates: &Rates,
    evidence: &mut [f64],
    live: &impl Fn() -> bool,
) -> Fallible<()> {
    let tables = (0..law.scenarios())
        .map(|t| blocks(law, start, panel.size, t, live))
        .collect::<Fallible<Vec<_>>>()?;
    let count = exact::count(panel.size)?;
    let mut prior = Vec::with_capacity(count);
    let mut terms = (0..law.scenarios())
        .map(|_| Vec::with_capacity(count))
        .collect::<Vec<_>>();
    exact::visit(panel.size, live, |world| {
        let p = log_prior(world, rates)?;
        prior.push(p);
        let Some(reviews) = panel.review_mass(world)? else {
            return Ok(());
        };
        let mut masks = [0usize; 8];
        for (i, &label) in world.iter().enumerate() {
            *masks.get_mut(label).ok_or(Invalid)? |= 1 << i;
        }
        for (table, values) in tables.iter().zip(&mut terms) {
            let mut value = p + reviews;
            for &mask in masks.iter().take_while(|&&m| m != 0) {
                value += at(table, mask)?;
            }
            values.push(bounded(value)?);
        }
        Ok(())
    })?;
    let normalizer = exact::normalize(&mut prior)?;
    for (log, values) in evidence.iter_mut().zip(&mut terms) {
        check(live)?;
        if values.is_empty() {
            return Err(SolveError::Infeasible);
        }
        *log = bounded(*log + (exact::normalize(values)? - normalizer))?;
    }
    Ok(())
}

fn compile(input: &Projection, live: &impl Fn() -> bool) -> Fallible<Law> {
    input.compile_checked(live).map_err(|e| match e {
        ModelError::Cancelled => SolveError::Cancelled,
        ModelError::Mass => Numeric,
        _ => Invalid,
    })
}

/// Learn a common finite parameter from independent experiments and
/// predict an unreviewed roster using the same typed support and laws.
/// The host must authorize the entire request, verify independence, and
/// fence all use of the result. Only exact requests without guides apply.
///
/// # Errors
/// Invalid designs, infeasible reviews, budget exhaustion, numerical loss
/// or withdrawal of authority withhold the entire result.
pub fn learn_predict(
    mut training: Projection,
    panels: &[Panel],
    forecast: Vec<Row>,
    request: &Request<'_>,
    live: impl Fn() -> bool,
) -> Fallible<Prediction> {
    check(&live)?;
    let (work, bytes) = reserve(&training, panels, forecast.len(), request)?;
    let law = compile(&training, &live)?;
    // Admit the full forecast before any world traversal. Its emissions
    // are independent of the mixture weights learned from training.
    training.observations.rows = forecast;
    let prediction = compile(&training, &live)?;
    drop(training);

    let mut evidence = vec![0.; law.scenarios()];
    let mut start = 0;
    for panel in panels {
        check(&live)?;
        check_range(&law, start, panel.size)?;
        let rates = Rates::new(request.selection.prior, panel.size)?;
        update(&law, panel, start, &rates, &mut evidence, &live)?;
        start += panel.size;
    }
    let mut weights = Vec::with_capacity(law.scenarios());
    for (t, x) in evidence.iter_mut().enumerate() {
        weights.push(bounded(*x + law.log_scenario(t).ok_or(Invalid)?)?);
        *x += law.total_offset();
    }
    let training_log_mass =
        exact::normalize(&mut weights)? + law.total_offset();
    if !training_log_mass.is_finite() ||
        evidence.iter().any(|x| !x.is_finite())
    {
        return Err(Numeric);
    }
    check(&live)?;
    let prediction = prediction
        .with_scenario_weights(&weights)
        .map_err(|_| Numeric)?;
    check_range(&prediction, 0, prediction.size())?;
    let mut run = infer(&prediction, request, &live)?;
    let prediction_log_mass =
        exact::evidence(&prediction, request.selection, &run, &live)?;
    run.report.work = work;
    run.report.bytes = bytes;
    check(&live)?;
    Ok(Prediction {
        weights,
        log_evidence: evidence,
        training_log_mass,
        prediction_log_mass,
        run,
    })
}
