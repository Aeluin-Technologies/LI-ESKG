//! A joint scenario/class refresh followed by random-order reallocation.
use super::{
    Fallible, Invalid, Law, Marginals, Method, Numeric, Rates, Request, Run,
    Stream, at, at_mut, check, incident, moves, score,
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
    Ok(Categorical::scale(&mut logs)?.draw(&logs, rng))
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
    retained: usize,
    normalizer: f64,
}

impl Block {
    fn change(&mut self, row: &[f64], sign: f64) {
        for (x, y) in self.logs.iter_mut().zip(row) {
            *x += sign * y
        }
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
            let mut mass = self.logs.clone();
            let h = Categorical::scale(&mut mass)?.draw(&mass, rng);
            at(classes, h)?
        };
        self.update(classes)
    }

    fn update(&mut self, classes: &[usize]) -> Fallible<()> {
        self.normalizer = if classes.is_empty() {
            lse(self.logs.iter().copied())?
        } else {
            lse(self
                .logs
                .iter()
                .zip(classes)
                .filter_map(|(&x, &c)| (c == self.retained).then_some(x)))?
        };
        Ok(())
    }

    fn predict(&self, row: &[f64], classes: &[usize]) -> Fallible<f64> {
        let values = self.logs.iter().zip(row).map(|(x, y)| x + y);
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
    occupied: usize,
    order: Vec<usize>,
    labels: Vec<usize>,
    mass: Vec<f64>,
}

impl<'a> Workspace<'a> {
    fn new(law: &Law, r: &Request<'_>, rates: &'a Rates) -> Fallible<Self> {
        let classes = match r.method {
            Method::Auxiliary => (0..law.states()).collect(),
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
        Ok(Self {
            rates,
            classes,
            queries,
            blocks: (0..n)
                .map(|_| Block {
                    size: 0,
                    logs: vec![0.; law.states()],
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
        for b in &mut self.blocks {
            b.size = 0;
            b.logs.copy_from_slice(prior);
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
        let current = at_mut(&mut self.blocks, at(&self.labels, i)?)?;
        current.size = current.size.checked_sub(1).ok_or(Invalid)?;
        if current.size == 0 {
            self.occupied -= 1;
            current.logs.copy_from_slice(prior);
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
                    b.predict(row, &self.classes)?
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
        }
        let slot = distribution.draw(&self.mass, rng);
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

pub(super) fn sample(
    law: &Law,
    r: &Request<'_>,
    rates: &Rates,
    run: &mut Run,
    live: &impl Fn() -> bool,
) -> Fallible<()> {
    let b = r.budget;
    let mut state = Workspace::new(law, r, rates)?;
    let mut summary = Marginals::new(r.queries.len());
    let mass = 1. / (b.chains * b.draws) as f64;
    let mut rng = Stream(b.seed);
    for chain in 0..b.chains {
        rng.shuffle(&mut state.order)?;
        let width = match chain {
            0 => 1,
            1 => law.size(),
            _ => chain,
        };
        for (slot, i) in state.labels.iter_mut().zip(&state.order) {
            *slot = *i / width
        }
        for sweep in 0..b.burn + b.draws {
            check(live)?;
            let t = scenario(law, &state.labels, &mut rng)?;
            state.reset(law, t, &mut rng)?;
            let prior = law.log_prior(t).ok_or(Invalid)?;
            let save = sweep >= b.burn;
            rng.shuffle(&mut state.order)?;
            for k in 0..state.order.len() {
                check(live)?;
                state.step(
                    at(&state.order, k)?,
                    prior,
                    &mut rng,
                    save.then_some(summary.chain.as_mut_slice()),
                )?;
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
                run.report.log_weights.push(score(law, &world, rates)?);
                run.report.worlds.push(world);
                run.masses.push(mass);
                run.scenarios.push(t);
            }
        }
        summary.finish_chain(b.draws)?;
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
