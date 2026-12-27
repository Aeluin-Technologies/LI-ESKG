//! Experimental full-roster inference with one latent draw per block
//! and field. All kernels target the same marginal law on partitions.
#![deny(missing_docs, unsafe_code)]

use li_core::likelihood::{Emission, Observations};
use li_core::partition::Selection;
use li_core::population::{Budget, PopulationPin, Report};

use super::kernel::{Rates, Stream};
use super::{Marginals, at, at_mut};
use crate::finite::SolveError::{self, Invalid, Numeric};

/// Choice of transition kernel. No effect on the target density.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Method {
    /// Retain latent fields in occupied blocks, integrating singleton births.
    Auxiliary,
    /// Marginalize the first field for every move. Retain all other fields.
    Partial,
    /// Integrate every latent attribute analytically.
    Collapsed,
    /// Collapsed sweep and one uniform-anchor split or merge.
    UniformSplit,
    /// Same Metropolis move with random agreement or global anchors.
    GuidedSplit,
}
impl Method {
    fn retain(self, f: usize) -> bool {
        self == Self::Auxiliary || (self == Self::Partial && f > 0)
    }
}

/// A finite research sample. No release or convergence authority.
#[derive(Debug)]
pub struct Run {
    /// All upper-triangle pairs in lexicographic row order.
    pub report: Report,
    /// Number of split proposals, including burn-in.
    pub proposed_splits: usize,
    /// Number of merge proposals, including burn-in.
    pub proposed_merges: usize,
    /// Accepted splits, including burn-in.
    pub accepted_splits: usize,
    /// Accepted merges, including burn-in.
    pub accepted_merges: usize,
}

type ResultOf<T> = Result<T, SolveError>;

// K times the latent posterior, represented with a common floor and
// sparse excess. No subtraction of nearly equal probabilities on redraw.
#[derive(Default, Clone)]
struct Belief {
    floor: f64,
    excess: Vec<(usize, f64)>,
    latent: usize,
}
impl Belief {
    fn condition(
        &mut self,
        rows: &[usize],
        k: usize,
        col: &[Option<Emission>],
        scratch: &mut [f64],
    ) -> ResultOf<f64> {
        self.excess.clear();
        let mut peak = 0.0_f64;
        let mut log = 0.;
        for &i in rows {
            if let Some(e) = at(col, i)? {
                let t = at_mut(scratch, e.category)?;
                if *t == 0. {
                    self.excess.push((e.category, 0.));
                }
                *t += e.contrast;
                peak = peak.max(*t);
                log += e.noise.ln();
            }
        }
        let base = (-peak).exp();
        let mut total = k as f64 * base;
        for (x, w) in &mut self.excess {
            let t = std::mem::take(at_mut(scratch, *x)?);
            *w = (t - peak).exp() * (-(-t).exp_m1());
            total += *w;
        }
        let z = total / k as f64;
        self.floor = base / z;
        for (_, w) in &mut self.excess {
            *w /= z;
        }
        Ok(log + peak + z.ln())
    }

    fn draw(&mut self, k: usize, rng: &mut Stream) -> ResultOf<()> {
        let mut r = rng.uniform() * k as f64;
        if r < self.floor * k as f64 {
            self.latent = uniform_index(rng, k);
            return Ok(());
        }
        r -= self.floor * k as f64;
        for &(x, w) in &self.excess {
            r -= w;
            if r < 0. {
                self.latent = x;
                return Ok(());
            }
        }
        if r > 1e-10 * k as f64 {
            return Err(Numeric);
        }
        self.latent = self.excess.last().ok_or(Numeric)?.0;
        Ok(())
    }

    fn predict(&self, k: usize, e: Emission, retain: bool) -> f64 {
        let r = if retain {
            if self.latent == e.category {
                k as f64
            } else {
                0.
            }
        } else {
            self.floor
                + self
                    .excess
                    .iter()
                    .find(|(x, _)| *x == e.category)
                    .map_or(0., |&(_, v)| v)
        };
        e.noise + (1. - e.noise) * r
    }
}

fn uniform_index(rng: &mut Stream, n: usize) -> usize {
    (rng.uniform() * n as f64) as usize
}

struct Block {
    members: Vec<usize>,
    belief: Vec<Belief>,
    score: f64,
}

struct Model<'a> {
    obs: &'a Observations,
    rates: Rates,
    method: Method,
    joins: Vec<f64>,
}

struct State {
    slots: Vec<Block>,
    labels: Vec<usize>,
    occupied: usize,
    scratch: Vec<f64>,
    weights: Vec<f64>,
}

impl State {
    fn new(
        model: &Model<'_>,
        labels: Vec<usize>,
        rng: &mut Stream,
    ) -> ResultOf<Self> {
        let n = model.obs.size();
        let mut slots = (0..n)
            .map(|_| Block {
                members: Vec::new(),
                belief: vec![Belief::default(); model.obs.fields().len()],
                score: 0.,
            })
            .collect::<Vec<_>>();
        for (i, &j) in labels.iter().enumerate() {
            slots.get_mut(j).ok_or(Invalid)?.members.push(i);
        }
        let occupied = slots.iter().filter(|b| !b.members.is_empty()).count();
        let mut state = Self {
            slots,
            labels,
            occupied,
            scratch: vec![0.; 4096],
            weights: vec![0.; n],
        };
        for j in 0..n {
            if !state.slots.get(j).ok_or(Invalid)?.members.is_empty() {
                state.refresh(j, model, Some(rng))?;
            }
        }
        Ok(state)
    }

    fn refresh(
        &mut self,
        j: usize,
        model: &Model<'_>,
        mut draw: Option<&mut Stream>,
    ) -> ResultOf<()> {
        let block = self.slots.get_mut(j).ok_or(Invalid)?;
        block.score = at(&model.joins, block.members.len())?;
        for (f, ((k, col), b)) in
            model.obs.fields().zip(&mut block.belief).enumerate()
        {
            block.score +=
                b.condition(&block.members, k, col, &mut self.scratch)?;
            if model.method.retain(f)
                && let Some(rng) = draw.as_deref_mut()
            {
                b.draw(k, rng)?;
            }
        }
        Ok(())
    }

    fn target(&self, model: &Model<'_>) -> ResultOf<f64> {
        let births = model.rates.birth.get(..self.occupied).ok_or(Invalid)?;
        let score = births.iter().sum::<f64>()
            + self.slots.iter().map(|b| b.score).sum::<f64>();
        if !score.is_finite() {
            return Err(Numeric);
        }
        Ok(score)
    }

    fn canonical(&self) -> ResultOf<Vec<usize>> {
        let mut map = vec![None; self.labels.len()];
        let mut k = 0;
        self.labels
            .iter()
            .map(|&z| {
                let x = at_mut(&mut map, z)?;
                Ok(*x.get_or_insert_with(|| {
                    k += 1;
                    k - 1
                }))
            })
            .collect()
    }

    fn site(
        &mut self,
        i: usize,
        model: &Model<'_>,
        rng: &mut Stream,
        tally: Option<&mut [(f64, f64)]>,
    ) -> ResultOf<()> {
        let n = self.labels.len();
        let old = at(&self.labels, i)?;
        let b = self.slots.get_mut(old).ok_or(Invalid)?;
        let ix = b.members.iter().position(|&x| x == i).ok_or(Invalid)?;
        b.members.swap_remove(ix);
        if b.members.is_empty() {
            self.occupied -= 1;
            b.score = 0.;
        } else {
            self.refresh(old, model, None)?;
        }
        let birth = self
            .slots
            .iter()
            .position(|b| b.members.is_empty())
            .ok_or(Invalid)?;
        let mut total = 0.;
        let mut mode = birth;
        let mut largest = 0.;
        for (j, (dest, w)) in
            self.slots.iter().zip(&mut self.weights).enumerate()
        {
            if j == birth {
                *w = at(&model.rates.birth, self.occupied)?.exp();
            } else if dest.members.is_empty() {
                *w = 0.;
                continue;
            } else {
                *w = at(&model.rates.join, dest.members.len())?.exp();
                for (f, ((k, col), b)) in
                    model.obs.fields().zip(&dest.belief).enumerate()
                {
                    if let Some(e) = at(col, i)? {
                        *w *= b.predict(k, e, model.method.retain(f));
                    }
                }
            }
            if !w.is_normal() || *w <= 0. {
                return Err(Numeric);
            }
            if *w > largest {
                mode = j;
                largest = *w;
            }
            total += *w;
        }
        let rest = self
            .weights
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != mode)
            .map(|(_, w)| w)
            .sum::<f64>();
        if let Some(t) = tally {
            for (j, &z) in self.labels.iter().enumerate() {
                if j == i {
                    continue;
                }
                let (l, r) = (i.min(j), i.max(j));
                let key = l * (2 * n - l - 1) / 2 + r - l - 1;
                let v = at(&self.weights, z)?;
                let sum = at_mut(t, key)?;
                sum.0 += v / total;
                sum.1 += if z == mode { rest } else { total - v } / total;
            }
        }
        let mut u = rng.uniform() * total;
        let mut chosen = mode;
        for (j, &w) in self.weights.iter().enumerate() {
            if j != mode {
                if u < w {
                    chosen = j;
                    break;
                }
                u -= w;
            }
        }
        self.slots.get_mut(chosen).ok_or(Invalid)?.members.push(i);
        *at_mut(&mut self.labels, i)? = chosen;
        self.occupied += usize::from(chosen == birth);
        self.refresh(
            chosen,
            model,
            if chosen == birth { Some(rng) } else { None },
        )
    }

    fn sweep(
        &mut self,
        model: &Model<'_>,
        rng: &mut Stream,
        mut tally: Option<&mut [(f64, f64)]>,
        live: &impl Fn() -> bool,
    ) -> ResultOf<()> {
        let mut order = (0..self.labels.len()).collect::<Vec<_>>();
        rng.shuffle(&mut order)?;
        for i in order {
            if !live() {
                return Err(SolveError::Cancelled);
            }
            self.site(i, model, rng, tally.as_deref_mut())?;
        }
        // Only retained coordinates are refreshed. Discarded latent
        // values never enter an uncollapsed update later in the sweep.
        for b in &mut self.slots {
            if b.members.is_empty() {
                continue;
            }
            for (f, ((k, _), belief)) in
                model.obs.fields().zip(&mut b.belief).enumerate()
            {
                if model.method.retain(f) {
                    belief.draw(k, rng)?;
                }
            }
        }
        Ok(())
    }

    fn move_blocks(
        &mut self,
        model: &Model<'_>,
        rng: &mut Stream,
        run: &mut Run,
    ) -> ResultOf<()> {
        let (i, j) = anchors(model, rng)?;
        let a = at(&self.labels, i)?;
        let b = at(&self.labels, j)?;
        let split = a == b;
        let mut proposal = self.labels.clone();
        let mut correction = 0.;
        let unit = std::f64::consts::LN_2;
        if split {
            run.proposed_splits += 1;
            let spare = self
                .slots
                .iter()
                .position(|b| b.members.is_empty())
                .ok_or(Invalid)?;
            *at_mut(&mut proposal, j)? = spare;
            for (r, z) in proposal.iter_mut().enumerate() {
                if *z == a && r != i {
                    correction += unit;
                    if rng.uniform() < 0.5 {
                        *z = spare;
                    }
                }
            }
        } else {
            run.proposed_merges += 1;
            for (r, z) in proposal.iter_mut().enumerate() {
                if *z == a || *z == b {
                    *z = a;
                    if r != i && r != j {
                        correction -= unit;
                    }
                }
            }
        }
        let candidate = Self::new(model, proposal, rng)?;
        let log_alpha =
            candidate.target(model)? - self.target(model)? + correction;
        if rng.uniform().ln() < log_alpha {
            *self = candidate;
            run.accepted_splits += usize::from(split);
            run.accepted_merges += usize::from(!split);
        }
        Ok(())
    }
}

// Conditional on the fixed observations, the same ordered anchors have
// the same probability in both directions. No truth or labels enter here.
fn anchors(model: &Model<'_>, rng: &mut Stream) -> ResultOf<(usize, usize)> {
    let n = model.obs.size();
    let i = uniform_index(rng, n);
    if model.method == Method::GuidedSplit && rng.uniform() < 0.8 {
        let f = uniform_index(rng, model.obs.fields().len());
        let (_, col) = model.obs.fields().nth(f).ok_or(Invalid)?;
        if let Some(e) = at(col, i)? {
            let peers = col
                .iter()
                .enumerate()
                .filter_map(|(j, o)| {
                    (i != j && o.is_some_and(|x| x.category == e.category))
                        .then_some(j)
                })
                .collect::<Vec<_>>();
            if !peers.is_empty() {
                return Ok((i, at(&peers, uniform_index(rng, peers.len()))?));
            }
        }
    }
    let j = uniform_index(rng, n - 1);
    Ok((i, j + usize::from(j >= i)))
}

/// Draw a joint research sample for a fixed, preauthorized projection.
/// Independent-singleton likelihoods are removed as a constant. All
/// predictive pairs are integrated at both site updates. The chain gap
/// refers to these conditional estimates, not the sampled indicators.
///
/// # Errors
/// Refuse incompatible priors, unsupported schedules, over-budget solves,
/// withdrawal, invalid probabilities or an inconsistent sample.
pub fn experiment(
    selection: Selection,
    obs: &Observations,
    method: Method,
    budget: Budget,
    live: impl Fn() -> bool,
) -> ResultOf<Run> {
    let n = obs.size();
    let f = obs.fields().len();
    PopulationPin::new(selection, n).map_err(|_| Invalid)?;
    if !budget.valid() || (method == Method::Partial && f < 2) {
        return Err(Invalid);
    }
    let q = n * (n - 1) / 2;
    let draws = budget.chains * budget.draws;
    let sweeps = budget.chains * (budget.burn + budget.draws);
    // Two states can coexist during a proposal. Allow slot-specific
    // high water capacities, even after many different large blocks.
    let bytes = (262144
        + 2 * n * (512 + n * (32 + 64 * f))
        + 128 * q
        + draws * (8 * n + 32)) as u64;
    let work =
        sweeps as u64 * (n as u64) * (n as u64 + 16) * (6 + 4 * f as u64);
    if bytes > budget.bytes || work > budget.work {
        return Err(SolveError::Budget);
    }
    if !live() {
        return Err(SolveError::Cancelled);
    }
    let rates = Rates::new(selection.prior, n)?;
    let mut joins = vec![0., 0.];
    let mut sum = 0.;
    for s in 1..n {
        sum += at(&rates.join, s)?;
        joins.push(sum);
    }
    let model = Model {
        obs,
        rates,
        method,
        joins,
    };
    let mut run = Run {
        proposed_splits: 0,
        proposed_merges: 0,
        accepted_splits: 0,
        accepted_merges: 0,
        report: Report {
            worlds: Vec::with_capacity(draws),
            log_weights: Vec::with_capacity(draws),
            probabilities: Vec::with_capacity(q),
            complements: Vec::with_capacity(q),
            max_gap: 0.,
            work,
            bytes,
        },
    };
    let mut summary = Marginals::new(q);
    let mut rng = Stream(budget.seed);
    for width in 1..=budget.chains {
        let mut labels = (0..n).map(|i| i / width).collect::<Vec<_>>();
        rng.shuffle(&mut labels)?;
        let mut state = State::new(&model, labels, &mut rng)?;
        for t in 0..budget.burn + budget.draws {
            let keep = t >= budget.burn;
            state.sweep(
                &model,
                &mut rng,
                keep.then_some(&mut summary.chain),
                &live,
            )?;
            if matches!(method, Method::UniformSplit | Method::GuidedSplit) {
                state.move_blocks(&model, &mut rng, &mut run)?;
            }
            if keep {
                run.report.worlds.push(state.canonical()?);
                run.report.log_weights.push(state.target(&model)?);
            }
        }
        summary.finish_chain(budget.draws)?;
    }
    let r = &mut run.report;
    r.max_gap = summary.range.iter().map(|(a, b)| b - a).fold(0., f64::max);
    for (p, q) in summary.total {
        r.probabilities.push(p / (p + q));
        r.complements.push(q / (p + q));
    }
    if !live() {
        return Err(SolveError::Cancelled);
    }
    if !r.valid(n, q, budget) {
        return Err(Numeric);
    }
    Ok(run)
}
