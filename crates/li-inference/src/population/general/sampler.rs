//! A joint scenario/class refresh followed by random-order reallocation.
mod group;
pub(super) mod reseat;

use super::study::{Schedule, Supplement};
use super::{
    Fallible, Invalid, Law, Marginals, Method, Numeric, Rates, Request, Run,
    Stream, at, at_mut, check, incident, literal, moves, score,
};

struct Categorical {
    mode: usize,
    rest: f64,
}

impl Categorical {
    // All non-structural weights must survive scaling. A missing slot is
    // the only allowed -infinity. Keep the non-mode tail separately.
    fn scale(logs: &mut [f64]) -> Fallible<Self> {
        let (mode, &peak) = logs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .ok_or(Invalid)?;
        if !peak.is_finite() {
            return Err(Numeric);
        }
        let mut rest = 0.;
        for (i, x) in logs.iter_mut().enumerate() {
            if *x == f64::NEG_INFINITY {
                *x = 0.;
                continue;
            }
            *x = (*x - peak).exp();
            if !x.is_normal() {
                return Err(Numeric);
            }
            if i != mode {
                rest += *x
            }
        }
        Ok(Self { mode, rest })
    }

    fn draw(&self, mass: &[f64], rng: &mut Stream) -> usize {
        let mut target = rng.uniform() * (1. + self.rest);
        for (i, &w) in mass.iter().enumerate() {
            if i != self.mode {
                if target < w {
                    return i;
                }
                target -= w;
            }
        }
        self.mode
    }

    fn add(
        &self,
        slot: usize,
        p: f64,
        tally: &mut (f64, f64),
    ) -> Fallible<()> {
        let total = 1. + self.rest;
        let other = if slot == self.mode {
            self.rest
        } else {
            total - p
        };
        let (p, q) = (p / total, other / total);
        if !p.is_normal() || !q.is_normal() {
            return Err(Numeric);
        }
        tally.0 += p;
        tally.1 += q;
        Ok(())
    }
}

fn scenario(law: &Law, labels: &[usize], rng: &mut Stream) -> Fallible<usize> {
    if law.scenarios() == 1 {
        return Ok(0);
    }
    let mut logs = Vec::with_capacity(law.scenarios());
    for t in 0..law.scenarios() {
        logs.push(
            law.log_scenario(t).ok_or(Invalid)? +
                law.centered_world(t, labels).map_err(|_| Numeric)?,
        );
    }
    draw_log(logs.into_iter(), rng)
}

// Exponential race in log space. No near-zero latent coefficient is
// rounded to zero before a fresh observation can change its odds.
// Use 52-bit open-interval midpoint uniforms for finite scores.
fn draw_log(
    logs: impl Iterator<Item = f64>,
    rng: &mut Stream,
) -> Fallible<usize> {
    let mut best = None;
    let mut high = f64::NEG_INFINITY;
    for (i, log) in logs.enumerate() {
        let u = ((rng.uniform() / f64::EPSILON).floor() + 0.5) * f64::EPSILON;
        let value = log - (-u.ln()).ln();
        if !value.is_finite() {
            return Err(Numeric);
        }
        if value > high {
            best = Some(i);
            high = value;
        }
    }
    best.ok_or(Invalid)
}

// Normalize only inside each log sum. Never materialize trajectory
// probabilities as coefficients of the next row.
fn lse(values: impl Iterator<Item = f64> + Clone) -> Fallible<f64> {
    let peak = values.clone().fold(f64::NEG_INFINITY, f64::max);
    let result = peak + values.map(|v| (v - peak).exp()).sum::<f64>().ln();
    result.is_finite().then_some(result).ok_or(Numeric)
}

struct Block {
    size: usize,
    logs: Vec<f64>,
    error: Vec<f64>,
    retained: usize,
    normalizer: f64,
}

impl Block {
    fn change(&mut self, row: &[f64], sign: f64) {
        // Neumaier compensation keeps the residual when an extreme
        // emission is later removed from a still occupied block.
        for ((x, correction), y) in
            self.logs.iter_mut().zip(&mut self.error).zip(row)
        {
            let term = sign * y;
            let next = *x + term;
            *correction += if x.abs() >= term.abs() {
                (*x - next) + term
            } else {
                (term - next) + *x
            };
            *x = next;
        }
    }

    fn values(&self) -> impl Iterator<Item = f64> + Clone + '_ {
        self.logs.iter().zip(&self.error).map(|(x, e)| x + e)
    }

    fn refresh(
        &mut self,
        classes: &[usize],
        rng: &mut Stream,
    ) -> Fallible<()> {
        // A draw of h followed by g(h) has precisely the desired mass
        // F(B,c)/F(B). Avoid drawing any auxiliary when fully collapsed.
        self.retained = if classes.is_empty() {
            0
        } else {
            let h = draw_log(self.values(), rng)?;
            at(classes, h)?
        };
        self.update(classes)
    }

    fn update(&mut self, classes: &[usize]) -> Fallible<()> {
        self.normalizer = if classes.is_empty() {
            lse(self.values())?
        } else {
            lse(self
                .values()
                .zip(classes)
                .filter_map(|(x, &c)| (c == self.retained).then_some(x)))?
        };
        Ok(())
    }

    fn predict(&self, row: &[f64], classes: &[usize]) -> Fallible<f64> {
        let values = self.values().zip(row).map(|(x, y)| x + y);
        let joint = if classes.is_empty() {
            lse(values)?
        } else {
            lse(values
                .zip(classes)
                .filter_map(|(x, &c)| (c == self.retained).then_some(x)))?
        };
        Ok(joint - self.normalizer)
    }
}

struct Workspace<'a> {
    rates: &'a Rates,
    classes: Vec<usize>,
    blocks: Vec<Block>,
    rows: Vec<Vec<f64>>,
    queries: Vec<Vec<(usize, usize)>>,
    monitored: Vec<Vec<(usize, usize)>>,
    current: Vec<(f64, f64)>,
    literal_rows: &'a [literal::Row],
    counters: Vec<literal::Block>,
    occupied: usize,
    order: Vec<usize>,
    labels: Vec<usize>,
    mass: Vec<f64>,
}

impl<'a> Workspace<'a> {
    fn new(
        law: &Law,
        r: &Request<'_>,
        rates: &'a Rates,
        rows: &'a [literal::Row],
        monitor: &[usize],
    ) -> Fallible<Self> {
        let classes = match r.method {
            Method::Auxiliary | Method::TrajectoryReseat => {
                (0..law.states()).collect()
            },
            Method::Partial => (0..law.states())
                .map(|h| law.class(h).ok_or(Invalid))
                .collect::<Fallible<_>>()?,
            _ => vec![],
        };
        let n = law.size();
        let queries = incident(
            n,
            r.queries.iter().enumerate().map(|(e, &(i, j))| (i, j, e)),
        )?;
        let selected = monitor
            .iter()
            .enumerate()
            .map(|(index, &key)| {
                let (i, j) = at(r.queries, key)?;
                Ok((i, j, index))
            })
            .collect::<Fallible<Vec<_>>>()?;
        let monitored = if selected.is_empty() {
            vec![]
        } else {
            incident(n, selected.into_iter())?
        };
        Ok(Self {
            monitored,
            current: vec![(0., 0.); monitor.len()],
            literal_rows: rows,
            counters: (0..rows.len())
                .map(|_| literal::Block::default())
                .collect(),
            rates,
            classes,
            queries,
            blocks: (0..n)
                .map(|_| Block {
                    size: 0,
                    logs: vec![0.; law.states()],
                    error: vec![0.; law.states()],
                    normalizer: 0.,
                    retained: 0,
                })
                .collect(),
            rows: vec![vec![0.; law.states()]; n],
            occupied: 0,
            order: (0..n).collect(),
            labels: vec![0; n],
            mass: vec![0.; n],
        })
    }

    fn reset(
        &mut self,
        law: &Law,
        t: usize,
        rng: &mut Stream,
    ) -> Fallible<()> {
        let prior = law.log_prior(t).ok_or(Invalid)?;
        self.occupied = 0;
        self.current.fill((0., 0.));
        for block in &mut self.counters {
            *block = literal::Block::default();
        }
        for (&row, &label) in self.literal_rows.iter().zip(&self.labels) {
            at_mut(&mut self.counters, label)?.change(row, true)?;
        }
        for b in &mut self.blocks {
            b.size = 0;
            b.logs.copy_from_slice(prior);
            b.error.fill(0.);
        }
        for (i, (row, &label)) in
            self.rows.iter_mut().zip(&self.labels).enumerate()
        {
            let offset = law.offset(i).ok_or(Invalid)?;
            for (x, y) in row.iter_mut().zip(law.row(t, i).ok_or(Invalid)?) {
                *x = y - offset
            }
            let b = at_mut(&mut self.blocks, label)?;
            b.size += 1;
            b.change(row, 1.);
        }
        for b in &mut self.blocks {
            if b.size != 0 {
                b.refresh(&self.classes, rng)?;
                self.occupied += 1;
            }
        }
        Ok(())
    }

    fn step(
        &mut self,
        i: usize,
        prior: &[f64],
        rng: &mut Stream,
        tally: Option<&mut [(f64, f64)]>,
    ) -> Fallible<()> {
        let row = self.rows.get(i).ok_or(Invalid)?;
        let previous = at(&self.labels, i)?;
        let observed = self.literal_rows.get(i).copied();
        if let Some(fields) = observed {
            at_mut(&mut self.counters, previous)?.change(fields, false)?;
        }
        let current = at_mut(&mut self.blocks, previous)?;
        current.size = current.size.checked_sub(1).ok_or(Invalid)?;
        if current.size == 0 {
            self.occupied -= 1;
            current.logs.copy_from_slice(prior);
            current.error.fill(0.);
        } else {
            current.change(row, -1.);
            current.update(&self.classes)?;
        }
        let birth = self
            .blocks
            .iter()
            .position(|b| b.size == 0)
            .ok_or(Invalid)?;
        for (s, (b, x)) in self.blocks.iter().zip(&mut self.mass).enumerate() {
            *x = if b.size > 0 {
                at(&self.rates.join, b.size)? +
                    if let Some(fields) = observed {
                        self.counters.get(s).ok_or(Invalid)?.predict(fields)
                    } else {
                        b.predict(row, &self.classes)?
                    }
            } else if s == birth {
                at(&self.rates.birth, self.occupied)? +
                    lse(prior.iter().zip(row).map(|(x, y)| x + y))?
            } else {
                f64::NEG_INFINITY
            };
        }
        let distribution = Categorical::scale(&mut self.mass)?;
        if let Some(tally) = tally {
            for &(j, key) in self.queries.get(i).ok_or(Invalid)? {
                let s = at(&self.labels, j)?;
                distribution.add(
                    s,
                    at(&self.mass, s)?,
                    at_mut(tally, key)?,
                )?;
            }
            if let Some(edges) = self.monitored.get(i) {
                for &(j, index) in edges {
                    let s = at(&self.labels, j)?;
                    distribution.add(
                        s,
                        at(&self.mass, s)?,
                        at_mut(&mut self.current, index)?,
                    )?;
                }
            }
        }
        let slot = distribution.draw(&self.mass, rng);
        if let Some(fields) = observed {
            at_mut(&mut self.counters, slot)?.change(fields, true)?;
        }
        let block = at_mut(&mut self.blocks, slot)?;
        block.size += 1;
        block.change(row, 1.);
        if block.size == 1 {
            self.occupied += 1;
            block.refresh(&self.classes, rng)?;
        } else {
            block.update(&self.classes)?;
        }
        *at_mut(&mut self.labels, i)? = slot;
        Ok(())
    }

    fn canonical(&self) -> Fallible<Vec<usize>> {
        let mut seen = vec![None; self.labels.len()];
        let mut next = 0;
        self.labels
            .iter()
            .map(|&s| {
                let v = at_mut(&mut seen, s)?;
                Ok(*v.get_or_insert_with(|| {
                    next += 1;
                    next - 1
                }))
            })
            .collect()
    }
}

fn start_chain(
    state: &mut Workspace<'_>,
    chain: usize,
    rng: &mut Stream,
    seed: Option<u64>,
) -> Fallible<()> {
    if let Some(seed) = seed {
        // Reserve 2^32 SplitMix steps per scheduled chain. This is above
        // 864 + 5120 * 4 * 864 for the one-state literal law.
        *rng = Stream(seed.wrapping_add(
            ((chain as u64) << 32).wrapping_mul(0x9e3779b97f4a7c15),
        ));
        for (i, slot) in state.order.iter_mut().enumerate() {
            *slot = i;
        }
    }
    rng.shuffle(&mut state.order)?;
    let width = match chain {
        0 => 1,
        1 => state.labels.len(),
        _ => chain,
    };
    for (slot, i) in state.labels.iter_mut().zip(&state.order) {
        *slot = *i / width;
    }
    Ok(())
}

pub(super) fn sample(
    law: &Law,
    r: &Request<'_>,
    rates: &Rates,
    run: &mut Run,
    live: &impl Fn() -> bool,
    supplement: &mut Supplement<'_>,
) -> Fallible<()> {
    let b = r.budget;
    let mut allocation = (r.method == Method::TrajectoryReseat)
        .then(|| reseat::Allocation::new(law, r))
        .transpose()?;
    let mut state =
        Workspace::new(law, r, rates, supplement.rows, supplement.monitor)?;
    let mut summary = Marginals::new(r.queries.len());
    let mass = 1. / (b.chains * b.draws) as f64;
    let mut rng = Stream(b.seed);
    for chain in 0..b.chains {
        if allocation.is_some() {
            // Same initial partition widths as indexed collapse.
            for (i, label) in state.labels.iter_mut().enumerate() {
                *label = i / (chain + 1);
            }
            rng.shuffle(&mut state.labels)?;
        } else {
            start_chain(
                &mut state,
                chain,
                &mut rng,
                supplement.schedule.map(|_| b.seed),
            )?;
        }
        for sweep in 0..b.burn + b.draws {
            check(live)?;
            let t = scenario(law, &state.labels, &mut rng)?;
            state.reset(law, t, &mut rng)?;
            let prior = law.log_prior(t).ok_or(Invalid)?;
            if let Some(schedule) = supplement.schedule {
                match schedule {
                    Schedule::Double => {
                        rng.shuffle(&mut state.order)?;
                        for k in 0..state.order.len() {
                            check(live)?;
                            state.step(
                                at(&state.order, k)?,
                                prior,
                                &mut rng,
                                None,
                            )?;
                        }
                    },
                    Schedule::Field => {
                        group::sweep(
                            &mut state,
                            sweep % 2,
                            &mut rng,
                            &mut supplement.stats,
                            live,
                        )?;
                    },
                }
                check(live)?;
                state.reset(law, t, &mut rng)?;
            }
            let save = sweep >= b.burn;
            rng.shuffle(&mut state.order)?;
            let tally = save.then_some(summary.chain.as_mut_slice());
            if let Some(histories) = &mut allocation {
                histories.sweep(&mut state, prior, &mut rng, tally, live)?;
            } else {
                let mut tally = tally;
                for k in 0..state.order.len() {
                    check(live)?;
                    state.step(
                        at(&state.order, k)?,
                        prior,
                        &mut rng,
                        tally.as_deref_mut(),
                    )?;
                }
            }
            if matches!(r.method, Method::UniformSplit | Method::GuidedSplit) {
                moves::attempt(
                    law,
                    t,
                    rates,
                    r,
                    &mut state.labels,
                    run,
                    &mut rng,
                )?;
            }
            if save {
                let world = state.canonical()?;
                for &(yes, no) in &state.current {
                    if (yes + no - 2.).abs() > 1e-10 ||
                        !(yes / 2.).is_normal() ||
                        !(no / 2.).is_normal()
                    {
                        return Err(Numeric);
                    }
                    supplement.conditional.push((yes / 2., no / 2.));
                }
                run.report.log_weights.push(
                    score(law, &world, rates)? +
                        literal::adjustment(supplement.rows, &world)?,
                );
                run.report.worlds.push(world);
                run.masses.push(mass);
                run.scenarios.push(t);
            }
        }
        summary.finish_chain(b.draws)?;
    }
    if supplement.schedule.is_some() {
        supplement.stats.gaps =
            summary.range.iter().filter(|&&(x, y)| y - x > 0.10).count();
    }
    run.report.max_gap =
        summary.range.iter().map(|&(x, y)| y - x).fold(0., f64::max);
    for (yes, no) in summary.total {
        let (p, q) = (yes / (yes + no), no / (yes + no));
        if !p.is_normal() || !q.is_normal() {
            return Err(Numeric);
        }
        run.report.probabilities.push(p);
        run.report.complements.push(q);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use li_core::partition::Prior;

    use super::*;

    fn two_states() -> Block {
        Block {
            size: 1,
            logs: vec![0.4f64.ln(), 0.6f64.ln()],
            error: vec![0.; 2],
            retained: 0,
            normalizer: 0.,
        }
    }
    #[test]
    fn large_removal_preserves_another_rows_mass() -> Fallible<()> {
        let mut b = two_states();
        b.change(&[-1e8, -5e8], 1.);
        b.change(&[-0.2, -0.5], 1.);
        b.change(&[-1e8, -5e8], -1.);
        b.update(&[])?;
        assert!(
            (b.normalizer.exp() -
                (0.4 * (-0.2f64).exp() + 0.6 * (-0.5f64).exp()))
            .abs() <
                1e-12
        );
        Ok(())
    }

    #[test]
    fn singleton_birth_and_every_class_obey_balance() -> Fallible<()> {
        // Seat row b beside a or as a new block. At fixed retained
        // class of a there are 1+C possible worlds. The direct joint
        // weights sum over every compatible trajectory of each block.
        let prior = [0.1, 0.2, 0.3, 0.4];
        let first = [0.2f64, 0.3, 0.4, 0.5];
        let second = [0.7f64, 0.6, 0.8, 0.1];
        let rates = Rates::new(
            Prior::MicroEp {
                lambda_ppm: 1_000_000,
                discount_ppm: 0,
            },
            2,
        )?;
        for map in [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 2, 3]] {
            let count = 1 + map.iter().copied().max().ok_or(Invalid)?;
            for retained in 0..count {
                let mut b = Block {
                    size: 1,
                    logs: prior.map(f64::ln).to_vec(),
                    error: vec![0.; 4],
                    retained,
                    normalizer: 0.,
                };
                b.change(&first.map(f64::ln), 1.);
                b.update(&map)?;
                let join = at(&rates.join, 1)? +
                    b.predict(&second.map(f64::ln), &map)?;
                let child =
                    prior.iter().zip(second).map(|(p, y)| p * y).sum::<f64>();
                let birth = at(&rates.birth, 1)? + child.ln();
                let mut slots = [join, birth];
                let distribution = Categorical::scale(&mut slots)?;
                let mut tally = (0., 0.);
                distribution.add(0, at(&slots, 0)?, &mut tally)?;
                let mut joint = vec![0.; count + 1];
                let mut transition = vec![tally.0];
                transition.resize(count + 1, 0.);
                for (i, &c) in map.iter().enumerate() {
                    let new = at(&prior, i)? * at(&second, i)?;
                    *at_mut(&mut transition, c + 1)? += tally.1 * new / child;
                    if c != retained {
                        continue;
                    }
                    let present = at(&prior, i)? * at(&first, i)?;
                    *at_mut(&mut joint, 0)? += present * at(&second, i)?;
                    for (j, &other) in map.iter().enumerate() {
                        *at_mut(&mut joint, 1 + other)? +=
                            2. * present * at(&prior, j)? * at(&second, j)?;
                    }
                }
                for (&a, &pa) in joint.iter().zip(&transition) {
                    for (&b, &pb) in joint.iter().zip(&transition) {
                        assert!((a * pb - b * pa).abs() < 1e-12);
                    }
                }
            }
        }
        Ok(())
    }
}
