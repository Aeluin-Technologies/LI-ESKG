//! Exact grouping of otherwise identical pair-energy destinations.
//! No identifier persists across kernels. The draw order differs.
use super::{
    Distribution, Graph, Invalid, Numeric, Rates, SolveError, State, Stream,
    at, at_mut,
};

type Checked<T> = Result<T, SolveError>;

// A positive size denotes the entire bucket. A zero denotes a single
// exceptional destination including a birth or a corrected occupied slot.
struct Term {
    size: usize,
    first: usize,
    count: usize,
    weight: f64,
}

pub(in crate::population) struct Bins {
    slots: Vec<Vec<usize>>,
    position: Vec<usize>,
    active: Vec<usize>,
    inverse: Vec<usize>,
    special: Vec<bool>,
    touched: Vec<usize>,
    common: Vec<f64>,
    terms: Vec<Term>,
    pub(in crate::population) visits: u64,
}

impl Bins {
    pub(in crate::population) fn new(state: &State) -> Checked<Self> {
        let n = state.labels.len();
        // At most floor(n/s) simultaneous blocks of size s.
        let mut bins = Self {
            slots: (0..=n).map(|s| Vec::with_capacity(n / s.max(1))).collect(),
            position: vec![0; n],
            active: Vec::with_capacity(n),
            inverse: vec![0; n + 1],
            special: vec![false; n],
            touched: Vec::with_capacity(n),
            common: vec![0.; n + 1],
            terms: Vec::with_capacity(n + 1),
            visits: 0,
        };
        for (z, &s) in state.sizes.iter().enumerate() {
            bins.add(z, s)?;
        }
        Ok(bins)
    }

    fn add(&mut self, z: usize, s: usize) -> Checked<()> {
        let bucket = self.slots.get_mut(s).ok_or(Invalid)?;
        if s > 0 && bucket.is_empty() {
            *at_mut(&mut self.inverse, s)? = self.active.len();
            self.active.push(s);
        }
        *at_mut(&mut self.position, z)? = bucket.len();
        bucket.push(z);
        Ok(())
    }

    fn take(&mut self, z: usize, s: usize) -> Checked<()> {
        let bucket = self.slots.get_mut(s).ok_or(Invalid)?;
        let p = at(&self.position, z)?;
        if at(bucket, p)? != z {
            return Err(Invalid);
        }
        bucket.swap_remove(p);
        if let Some(&next) = bucket.get(p) {
            *at_mut(&mut self.position, next)? = p;
        }
        if s > 0 && bucket.is_empty() {
            let j = at(&self.inverse, s)?;
            if at(&self.active, j)? != s {
                return Err(Invalid);
            }
            self.active.swap_remove(j);
            if let Some(&next) = self.active.get(j) {
                *at_mut(&mut self.inverse, next)? = j;
            }
        }
        Ok(())
    }

    pub(super) fn conditional(
        &mut self,
        state: &mut State,
        i: usize,
        g: &Graph,
        rates: &Rates,
    ) -> Checked<Distribution> {
        let old = at(&state.labels, i)?;
        self.take(old, at(&state.sizes, old)?)?;
        state.remove(i)?;
        self.add(old, at(&state.sizes, old)?)?;
        self.terms.clear();
        for &(j, delta) in g.edges.get(i).ok_or(Invalid)? {
            let z = at(&state.labels, j)?;
            if !at(&self.special, z)? {
                self.take(z, at(&state.sizes, z)?)?;
                *at_mut(&mut self.special, z)? = true;
                *at_mut(&mut state.mass, z)? = 0.;
                self.touched.push(z);
            }
            *at_mut(&mut state.mass, z)? += delta;
        }
        let birth =
            *self.slots.first().and_then(|b| b.first()).ok_or(Invalid)?;
        let mut mode = birth;
        let mut high = at(&rates.birth, state.occupied)?;
        self.terms.push(Term {
            size: 0,
            first: birth,
            count: 1,
            weight: high,
        });
        for &s in &self.active {
            let group = self.slots.get(s).ok_or(Invalid)?;
            let first = *group.first().ok_or(Invalid)?;
            let weight = at(&rates.join, s)? + s as f64 * g.background;
            if weight > high {
                mode = first;
                high = weight;
            }
            self.terms.push(Term {
                size: s,
                first,
                count: group.len(),
                weight,
            });
        }
        for &z in &self.touched {
            let s = at(&state.sizes, z)?;
            let weight = at(&state.mass, z)?
                + (at(&rates.join, s)? + s as f64 * g.background);
            if weight > high {
                mode = z;
                high = weight;
            }
            self.terms.push(Term {
                size: 0,
                first: z,
                count: 1,
                weight,
            });
        }
        let mut rest = 0.;
        self.visits += self.terms.len() as u64;
        for term in &mut self.terms {
            let w = (term.weight - high).exp();
            if !w.is_normal() {
                return Err(Numeric);
            }
            if term.size == 0 {
                *at_mut(&mut state.mass, term.first)? = w;
            } else {
                *at_mut(&mut self.common, term.size)? = w;
            }
            term.weight = w * term.count as f64;
            rest += w * (term.count - usize::from(term.first == mode)) as f64;
        }
        Ok(Distribution { mode, rest })
    }

    pub(super) fn weight(&self, state: &State, z: usize) -> Checked<f64> {
        if at(&self.special, z)? {
            at(&state.mass, z)
        } else {
            at(&self.common, at(&state.sizes, z)?)
        }
    }

    fn pick(&self, dist: &Distribution, rng: &mut Stream) -> Checked<usize> {
        let mut r = rng.uniform() * (1. + dist.rest);
        let mut selected = None;
        for term in &self.terms {
            if term.first == dist.mode {
                selected = Some(term);
                continue;
            }
            if r < term.weight {
                selected = Some(term);
                break;
            }
            r -= term.weight;
        }
        let term = selected.ok_or(Invalid)?;
        if term.count == 1 {
            return Ok(term.first);
        }
        at(
            self.slots.get(term.size).ok_or(Invalid)?,
            (rng.uniform() * term.count as f64) as usize,
        )
    }

    pub(in crate::population) fn sweep(
        &mut self,
        state: &mut State,
        g: &Graph,
        rates: &Rates,
        rng: &mut Stream,
        mut tally: Option<&mut [(f64, f64)]>,
        live: &impl Fn() -> bool,
    ) -> Checked<()> {
        rng.shuffle(&mut state.order)?;
        for step in 0..state.order.len() {
            if !live() {
                return Err(SolveError::Cancelled);
            }
            let i = at(&state.order, step)?;
            let dist = self.conditional(state, i, g, rates)?;
            if let Some(t) = tally.as_deref_mut() {
                for &(j, key) in g.queries.get(i).ok_or(Invalid)? {
                    let z = at(&state.labels, j)?;
                    let (p, q) = dist.tails(z, self.weight(state, z)?);
                    let sum = at_mut(t, key)?;
                    sum.0 += p;
                    sum.1 += q;
                }
            }
            let chosen = self.pick(&dist, rng)?;
            while let Some(z) = self.touched.pop() {
                *at_mut(&mut self.special, z)? = false;
                self.add(z, at(&state.sizes, z)?)?;
            }
            let size = at_mut(&mut state.sizes, chosen)?;
            self.take(chosen, *size)?;
            state.occupied += usize::from(*size == 0);
            *size += 1;
            self.add(chosen, *size)?;
            *at_mut(&mut state.labels, i)? = chosen;
        }
        Ok(())
    }
}
