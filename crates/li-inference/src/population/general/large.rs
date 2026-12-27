//! Indexed fully collapsed transition for a fixed finite trajectory law.
//! Empty slots carry log zero. Every occupied slot remains reachable.
//! See docs/general/Protocol.md and Inference.md for the factorization.
use super::{
    Fallible, Invalid, Law, Marginals, Numeric, Rates, Report, Request, Run,
    SolveError, Stream, at, at_mut, check, incident, log_prior,
};

#[cfg(test)]
mod checks;

const ZERO: f64 = f64::NEG_INFINITY;

fn plus(a: f64, b: f64) -> f64 {
    if a == ZERO {
        return b;
    }
    if b == ZERO {
        return a;
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

fn sum(x: &[f64]) -> Fallible<f64> {
    let max = x.iter().copied().fold(ZERO, f64::max);
    if !max.is_finite() {
        return Err(Numeric);
    }
    Ok(max + x.iter().map(|&v| (v - max).exp()).sum::<f64>().ln())
}

// Gumbel-max on a finite log support. Take an open lower endpoint so
// the generator's zero cannot be mistaken for an infinite perturbation.
fn pick(weights: &[f64], rng: &mut Stream) -> Fallible<usize> {
    let mut best = ZERO;
    let mut selected = None;
    for (i, &w) in weights.iter().enumerate() {
        if w == ZERO {
            continue;
        }
        if !w.is_finite() {
            return Err(Numeric);
        }
        let u = rng.uniform().max(0.5 / (1_u64 << 53) as f64);
        let perturbed = w - (-u.ln()).ln();
        if perturbed > best {
            best = perturbed;
            selected = Some(i)
        }
    }
    selected.ok_or(Numeric)
}

struct Tree {
    start: usize,
    width: usize,
    nodes: Vec<f64>,
}
impl Tree {
    fn new(n: usize, width: usize) -> Self {
        let start = n.next_power_of_two();
        Self {
            start,
            width,
            nodes: vec![ZERO; 2 * start * width],
        }
    }

    fn node(&self, i: usize) -> Fallible<&[f64]> {
        self.nodes
            .get(i * self.width..(i + 1) * self.width)
            .ok_or(Invalid)
    }

    fn leaf(&mut self, slot: usize, weight: &[f64]) -> Fallible<()> {
        if weight.len() != self.width {
            return Err(Invalid);
        }
        let start = (slot + self.start) * self.width;
        self.nodes
            .get_mut(start..start + self.width)
            .ok_or(Invalid)?
            .copy_from_slice(weight);
        Ok(())
    }

    fn parent(&mut self, i: usize) -> Fallible<()> {
        let (prefix, children) = self
            .nodes
            .split_at_mut_checked(2 * i * self.width)
            .ok_or(Invalid)?;
        let dest = prefix
            .get_mut(i * self.width..(i + 1) * self.width)
            .ok_or(Invalid)?;
        let (left, right) =
            children.split_at_checked(self.width).ok_or(Invalid)?;
        for ((v, &a), &b) in dest
            .iter_mut()
            .zip(left)
            .zip(right.get(..self.width).ok_or(Invalid)?)
        {
            *v = plus(a, b);
        }
        Ok(())
    }

    fn set(&mut self, slot: usize, weight: &[f64]) -> Fallible<()> {
        self.leaf(slot, weight)?;
        let mut i = (self.start + slot) / 2;
        while i > 0 {
            self.parent(i)?;
            i /= 2;
        }
        Ok(())
    }

    fn tails(&self, slot: usize, h: usize) -> Fallible<(f64, f64)> {
        let mut i = self.start + slot;
        let yes = at(self.node(i)?, h)?;
        let mut no = ZERO;
        while i > 1 {
            no = plus(no, at(self.node(i ^ 1)?, h)?);
            i /= 2;
        }
        Ok((yes, no))
    }

    fn draw(&self, h: usize, rng: &mut Stream) -> Fallible<usize> {
        let mut i = 1;
        while i < self.start {
            let left = at(self.node(2 * i)?, h)?;
            let right = at(self.node(2 * i + 1)?, h)?;
            i = 2 * i + pick(&[left, right], rng)?;
        }
        Ok(i - self.start)
    }
}

struct Index {
    t: usize,
    sizes: Vec<usize>,
    free: Vec<usize>,
    labels: Vec<usize>,
    tree: Tree,
    stats: Vec<f64>,
    correction: Vec<f64>,
    leaf: Vec<f64>,
    row: Vec<f64>,
    options: Vec<f64>,
}

impl Index {
    fn new(law: &Law, width: usize, rng: &mut Stream) -> Fallible<Self> {
        let n = law.size();
        let h = law.states();
        let mut labels = (0..n).map(|i| i / width).collect::<Vec<_>>();
        rng.shuffle(&mut labels)?;
        Ok(Self {
            t: 0,
            sizes: vec![0; n],
            free: Vec::with_capacity(n),
            labels,
            tree: Tree::new(n, h),
            stats: vec![0.; n * h],
            correction: vec![0.; n * h],
            leaf: vec![ZERO; h],
            row: vec![0.; h],
            options: Vec::with_capacity(h + 1),
        })
    }

    fn emission(&mut self, law: &Law, i: usize) -> Fallible<()> {
        let offset = law.offset(i).ok_or(Invalid)?;
        for (x, v) in
            self.row.iter_mut().zip(law.row(self.t, i).ok_or(Invalid)?)
        {
            *x = *v - offset;
        }
        Ok(())
    }

    fn update(&mut self, law: &Law, slot: usize, add: bool) -> Fallible<()> {
        let size = at_mut(&mut self.sizes, slot)?;
        let h = self.row.len();
        let stats = self
            .stats
            .get_mut(slot * h..(slot + 1) * h)
            .ok_or(Invalid)?;
        let correction = self
            .correction
            .get_mut(slot * h..(slot + 1) * h)
            .ok_or(Invalid)?;
        if add {
            if *size == 0 {
                stats.copy_from_slice(law.log_prior(self.t).ok_or(Invalid)?);
                correction.fill(0.);
            }
            *size += 1;
        } else {
            *size = size.checked_sub(1).ok_or(Invalid)?;
            if *size == 0 {
                stats.fill(0.);
                correction.fill(0.);
                self.free.push(slot);
                return Ok(());
            }
        }
        // Neumaier compensation survives removing a term much larger
        // than all the evidence left in the destination.
        for ((s, c), &x) in stats.iter_mut().zip(correction).zip(&self.row) {
            let v = if add { x } else { -x };
            let next = *s + v;
            *c += if s.abs() >= v.abs() {
                (*s - next) + v
            } else {
                (v - next) + *s
            };
            *s = next;
        }
        Ok(())
    }

    fn weights(&mut self, slot: usize, rates: &Rates) -> Fallible<()> {
        let s = at(&self.sizes, slot)?;
        // A full roster is never queried until after a removal.
        if s == 0 || s == self.labels.len() {
            self.leaf.fill(ZERO);
            return Ok(());
        }
        let h = self.row.len();
        let entry = self.stats.get(slot * h..(slot + 1) * h).ok_or(Invalid)?;
        let correction = self
            .correction
            .get(slot * h..(slot + 1) * h)
            .ok_or(Invalid)?;
        for ((target, &v), &c) in
            self.leaf.iter_mut().zip(entry).zip(correction)
        {
            *target = v + c;
        }
        let z = sum(&self.leaf)?;
        let join = at(&rates.join, s)?;
        for v in &mut self.leaf {
            *v = (*v - z) + join;
        }
        Ok(())
    }

    fn rebuild(&mut self, law: &Law, rates: &Rates, t: usize) -> Fallible<()> {
        self.t = t;
        self.sizes.fill(0);
        self.free.clear();
        for i in 0..self.labels.len() {
            self.emission(law, i)?;
            self.update(law, at(&self.labels, i)?, true)?;
        }
        for slot in 0..self.sizes.len() {
            if at(&self.sizes, slot)? == 0 {
                self.free.push(slot);
            }
            self.weights(slot, rates)?;
            self.tree.leaf(slot, &self.leaf)?;
        }
        for i in (1..self.tree.start).rev() {
            self.tree.parent(i)?;
        }
        Ok(())
    }

    fn change(
        &mut self,
        law: &Law,
        rates: &Rates,
        i: usize,
        slot: usize,
        add: bool,
    ) -> Fallible<()> {
        if add {
            *at_mut(&mut self.labels, i)? = slot;
        } else {
            self.emission(law, i)?;
        }
        self.update(law, slot, add)?;
        self.weights(slot, rates)?;
        self.tree.set(slot, &self.leaf)
    }

    fn prepare(
        &mut self,
        law: &Law,
        rates: &Rates,
        i: usize,
    ) -> Fallible<f64> {
        self.emission(law, i)?;
        let k = self.sizes.len() - self.free.len();
        self.options.clear();
        self.options.extend(
            self.row
                .iter()
                .zip(law.log_prior(self.t).ok_or(Invalid)?)
                .map(|(x, p)| x + p),
        );
        let birth = at(&rates.birth, k)? + sum(&self.options)?;
        self.options.clear();
        self.options.extend(
            self.row.iter().zip(self.tree.node(1)?).map(|(x, p)| x + p),
        );
        self.options.push(birth);
        Ok(birth)
    }

    fn probability(&self, slot: usize, birth: f64) -> Fallible<(f64, f64)> {
        let (mut yes, mut no) = (ZERO, birth);
        for (h, &x) in self.row.iter().enumerate() {
            let (y, n) = self.tree.tails(slot, h)?;
            yes = plus(yes, x + y);
            no = plus(no, x + n);
        }
        let z = plus(yes, no);
        let p = (yes - z).exp();
        let q = (no - z).exp();
        if !p.is_normal() || !q.is_normal() || (p + q - 1.).abs() >= 1e-10 {
            return Err(Numeric);
        }
        Ok((p, q))
    }

    fn sample(&mut self, rng: &mut Stream) -> Fallible<usize> {
        let h = pick(&self.options, rng)?;
        if h == self.row.len() {
            self.free.pop().ok_or(Invalid)
        } else {
            self.tree.draw(h, rng)
        }
    }

    fn canonical(&self) -> Fallible<Vec<usize>> {
        let mut ids = vec![None; self.labels.len()];
        let mut next = 0;
        self.labels
            .iter()
            .map(|&s| {
                let x = at_mut(&mut ids, s)?;
                Ok(*x.get_or_insert_with(|| {
                    next += 1;
                    next - 1
                }))
            })
            .collect()
    }
}
fn reserve(law: &Law, r: &Request<'_>) -> Fallible<(u64, u64)> {
    let b = r.budget;
    if !b.valid() {
        return Err(SolveError::Budget);
    }
    // Validated n<=4096, H<=64, T<=4, q,m<=524288 and bounded sweeps.
    // Charge two query directions, logarithmic updates and a full bottom-up
    // rebuild each sweep. Encoded copies have an independent bridge limit.
    let n = law.size() as u64;
    let h = law.states() as u64;
    let t = law.scenarios() as u64;
    let q = r.queries.len() as u64;
    let m = r.guides.len() as u64;
    let levels = u64::from(n.next_power_of_two().ilog2()) + 1;
    let draws = (b.draws * b.chains) as u64;
    let sweeps = ((b.draws + b.burn + 1) * b.chains) as u64;
    let work = sweeps *
        (n * (h * (8 * levels + 48 + 16 * t) + 64) + q * h * 4 * levels) +
        m +
        q;
    let bytes = 65536 +
        1024 * n +
        64 * n * h * (t + 1) +
        192 * q +
        32 * m +
        draws * (8 * n + 128);
    if work > b.work || bytes > b.bytes {
        return Err(SolveError::Budget);
    }
    Ok((work, bytes))
}

fn scenario_weights(law: &Law, labels: &[usize]) -> Fallible<Vec<f64>> {
    (0..law.scenarios())
        .map(|t| {
            Ok(law.log_scenario(t).ok_or(Invalid)? +
                law.centered_world(t, labels).map_err(|_| Numeric)?)
        })
        .collect()
}

pub(super) fn indexed(
    law: &Law,
    r: &Request<'_>,
    live: &impl Fn() -> bool,
) -> Fallible<Run> {
    let (work, bytes) = reserve(law, r)?;
    let b = r.budget;
    let n = law.size();
    let draws = b.draws * b.chains;
    let rates = Rates::new(r.selection.prior, n)?;
    let queries = incident(
        n,
        r.queries.iter().enumerate().map(|(k, &(i, j))| (i, j, k)),
    )?;
    let mut summary = Marginals::new(r.queries.len());
    let mut worlds = Vec::with_capacity(draws);
    let mut log_weights = Vec::with_capacity(draws);
    let mut scenarios = Vec::with_capacity(draws);
    let mut rng = Stream(b.seed);
    let mut order = (0..n).collect::<Vec<_>>();
    for width in 1..=b.chains {
        let mut state = Index::new(law, width, &mut rng)?;
        let mut weights = scenario_weights(law, &state.labels)?;
        for sweep in 0..b.burn + b.draws {
            check(live)?;
            let t = pick(&weights, &mut rng)?;
            state.rebuild(law, &rates, t)?;
            rng.shuffle(&mut order)?;
            for &i in &order {
                check(live)?;
                state.change(law, &rates, i, at(&state.labels, i)?, false)?;
                let born = state.prepare(law, &rates, i)?;
                if sweep >= b.burn {
                    for &(j, k) in queries.get(i).ok_or(Invalid)? {
                        let (p, q) =
                            state.probability(at(&state.labels, j)?, born)?;
                        let pair = at_mut(&mut summary.chain, k)?;
                        pair.0 += p;
                        pair.1 += q;
                    }
                }
                let slot = state.sample(&mut rng)?;
                state.change(law, &rates, i, slot, true)?;
            }
            let labels = state.canonical()?;
            weights = scenario_weights(law, &labels)?;
            if sweep >= b.burn {
                log_weights.push(log_prior(&labels, &rates)? + sum(&weights)?);
                worlds.push(labels);
                scenarios.push(t);
            }
        }
        summary.finish_chain(b.draws)?;
    }
    let max_gap = summary.range.iter().map(|&(a, b)| b - a).fold(0., f64::max);
    let (probabilities, complements) = summary
        .total
        .into_iter()
        .map(|(a, b)| (a / (a + b), b / (a + b)))
        .unzip();
    let report = Report {
        worlds,
        log_weights,
        probabilities,
        complements,
        max_gap,
        work,
        bytes,
    };
    if !report.valid(n, r.queries.len(), b) {
        return Err(Numeric);
    }
    Ok(Run {
        report,
        masses: vec![1. / draws as f64; draws],
        scenarios,
        proposed_splits: 0,
        proposed_merges: 0,
        accepted_splits: 0,
        accepted_merges: 0,
    })
}
