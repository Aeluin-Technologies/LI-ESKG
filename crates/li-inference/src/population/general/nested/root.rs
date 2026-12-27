//! Complete roster integration. Summaries condition on the running
//! nonfresh count. No row is excluded because of a key disagreement.
use super::marks::Marks;
use super::{Audit, Fallible, Invalid, Numeric, at, at_mut, check};
type Tail = (usize, usize, f64, f64);

#[derive(Default, Clone, Copy)]
struct Future {
    mass: f64,
    inv: f64,
    scale: f64,
    fresh: f64,
}
impl Future {
    fn add(&mut self, weight: f64, next: Self, excess: f64, a: &mut Audit) {
        self.mass += weight;
        self.inv += a.product(weight, next.inv);
        self.scale += a.product(weight, next.scale);
        self.fresh +=
            a.product(weight, next.fresh) + a.product(excess, next.scale);
    }
}
#[derive(Default, Clone, Copy)]
struct Past {
    mass: f64,
    excess: f64,
    size: f64,
}

struct Layer {
    start: usize,
    rows: Vec<Marks>,
    probability: Vec<Vec<f64>>,
    after: Vec<Future>,
}
impl Layer {
    fn width(&self) -> Fallible<usize> {
        Ok(self.rows.first().ok_or(Invalid)?.tags.len())
    }

    // Integrate all prior and future groups except the current J term.
    // Within a parent it is correlated with the two waiting tags.
    fn summarize(
        &self,
        before: &[Past],
        a: &mut Audit,
        live: &impl Fn() -> bool,
    ) -> Fallible<(Vec<Past>, Vec<Future>)> {
        let mut full = vec![Past::default(); self.after.len()];
        let mut within = vec![Future::default(); self.rows.len()];
        for (i, (past, weights)) in
            before.iter().zip(&self.probability).enumerate()
        {
            if i.is_multiple_of(32) {
                check(live)?;
            }
            for (m, (&w, row)) in weights.iter().zip(&self.rows).enumerate() {
                let j = i + m;
                let mass = a.product(w, past.mass);
                let extra = a.product(w, past.excess);
                let dest = at_mut(&mut full, j)?;
                dest.mass += mass;
                dest.excess += extra + a.product(mass, row.together);
                at_mut(&mut within, m)?.add(
                    mass,
                    at(&self.after, j)?,
                    extra,
                    a,
                );
            }
        }
        if (full.iter().map(|x| x.mass).sum::<f64>() - 1.).abs() < 1e-10 {
            Ok((full, within))
        } else {
            Err(Numeric)
        }
    }

    fn tag(
        &self,
        id: usize,
        before: &[Past],
        a: &mut Audit,
        live: &impl Fn() -> bool,
    ) -> Fallible<Vec<Past>> {
        let mut out = vec![Past::default(); self.after.len()];
        for (i, (past, weights)) in
            before.iter().zip(&self.probability).enumerate()
        {
            if i.is_multiple_of(32) {
                check(live)?;
            }
            for (m, (&w, row)) in weights.iter().zip(&self.rows).enumerate() {
                let dest = at_mut(&mut out, i + m)?;
                let single = at(&row.tags, id)?;
                let mass = a.product(w, past.mass);
                dest.mass += a.product(mass, single.wait.mass);
                let prior = a.product(w, past.excess);
                dest.excess += a.product(mass, single.wait.together) +
                    a.product(prior, single.wait.mass);
                dest.size += a.product(mass, single.seated.size);
            }
        }
        Ok(out)
    }

    fn within(
        &self,
        i: usize,
        j: usize,
        weights: &[Future],
        a: &mut Audit,
    ) -> Fallible<Tail> {
        let (mut same, mut split) = (0., 0.);
        for (row, w) in self.rows.iter().zip(weights) {
            let p = row.pair(i, j)?;
            let mixed = a.product(p.mixed.size, w.inv);
            let fresh = a.product(p.free.mass, w.fresh) +
                a.product(p.free.together, w.scale);
            same += a.product(p.linked, w.mass) + mixed + fresh;
            // These root-only mixed and fresh links are bounded by one half.
            split += a.product(p.split, w.mass) +
                (a.product(p.mixed.mass, w.mass) - mixed) +
                (a.product(p.free.mass, w.mass) - fresh);
        }
        let total = same + split;
        if !(same > 0. && split > 0. && (total - 1.).abs() < 1e-10) {
            return Err(Numeric);
        }
        Ok((self.start + i, self.start + j, same / total, split / total))
    }

    fn cross(
        &self,
        before: &[Past],
        same: &mut [f64],
        a: &mut Audit,
        live: &impl Fn() -> bool,
    ) -> Fallible<Vec<Past>> {
        let mut out = vec![Past::default(); self.after.len()];
        let mut by_count = vec![[0.; 3]; self.rows.len()];
        for (i, (past, weights)) in
            before.iter().zip(&self.probability).enumerate()
        {
            if i.is_multiple_of(16) {
                check(live)?;
            }
            for (m, (&w, row)) in weights.iter().zip(&self.rows).enumerate() {
                let j = i + m;
                let mass = a.product(w, past.mass);
                let extra = a.product(w, past.excess);
                let size = a.product(w, past.size);
                let dest = at_mut(&mut out, j)?;
                dest.mass += mass;
                dest.size += size;
                dest.excess += extra + a.product(mass, row.together);
                let next = at(&self.after, j)?;
                let base = a.product(size, next.inv) +
                    a.product(mass, next.fresh) +
                    a.product(extra, next.scale);
                let [b, inv, scale] = at_mut(&mut by_count, m)?;
                *b += base;
                *inv += a.product(mass, next.inv);
                *scale += a.product(mass, next.scale);
            }
        }
        // Sum by current occupancy before touching its tags. This avoids
        // a pass over every class for every prefix transition.
        for ([base, inv, scale], row) in by_count.into_iter().zip(&self.rows) {
            for (value, single) in same.iter_mut().zip(&row.tags) {
                *value += a.product(base, single.wait.mass) +
                    a.product(inv, single.seated.size) +
                    a.product(scale, single.wait.together);
            }
        }
        Ok(out)
    }
}

fn backward(
    tables: Vec<Vec<Marks>>,
    n: usize,
    width: usize,
    a: &mut Audit,
    live: &impl Fn() -> bool,
) -> Fallible<(f64, Vec<Layer>)> {
    let mut after = Vec::new();
    let mut scores = Vec::new();
    let mut log = 0.;
    for m in 0..=n {
        let d = (n + m) as f64;
        scores.push(log);
        log -= (m as f64 / n as f64).ln_1p();
        after.push(Future {
            mass: 1.,
            inv: 1. / d,
            scale: 1. / (d * (d + 1.)),
            fresh: (d + m as f64) / (d * (d + 1.)),
        });
    }
    let mut start = width;
    let mut layers = Vec::new();
    for rows in tables.into_iter().rev() {
        start = start
            .checked_sub(rows.first().ok_or(Invalid)?.tags.len())
            .ok_or(Invalid)?;
        let mut prefix = Vec::new();
        let mut prior = Vec::new();
        let mut probability = Vec::new();
        for (i, window) in scores.windows(rows.len()).enumerate() {
            if i.is_multiple_of(32) {
                check(live)?;
            }
            let mut terms: Vec<_> =
                rows.iter().zip(window).map(|(r, s)| r.log + s).collect();
            prior.push(a.normalize(&mut terms)?);
            let mut before = Future::default();
            for ((&w, r), &next) in
                terms.iter().zip(&rows).zip(after.iter().skip(i))
            {
                let extra = a.product(w, r.together);
                before.add(w, next, extra, a);
            }
            probability.push(terms);
            prefix.push(before);
        }
        layers.push(Layer {
            start,
            rows,
            probability,
            after,
        });
        after = prefix;
        scores = prior;
    }
    if start != 0 || scores.len() != 1 {
        return Err(Invalid);
    }
    layers.reverse();
    Ok((at(&scores, 0)?, layers))
}

pub(super) fn infer(
    tables: Vec<Vec<Marks>>,
    sizes: &[usize],
    n: usize,
    a: &mut Audit,
    live: &impl Fn() -> bool,
) -> Fallible<(f64, Vec<Tail>)> {
    let (log, layers) = backward(tables, n, sizes.len(), a, live)?;
    let mut before = vec![Past {
        mass: 1.,
        ..Past::default()
    }];
    let mut tails = Vec::with_capacity(sizes.len() * (sizes.len() + 1) / 2);
    for (index, layer) in layers.iter().enumerate() {
        let (full, within) = layer.summarize(&before, a, live)?;
        for id in 0..layer.width()? {
            let i = id + layer.start;
            for j in id..layer.width()? {
                check(live)?;
                if id != j || at(sizes, i)? > 1 {
                    tails.push(layer.within(id, j, &within, a)?);
                }
            }
            let mut tag = layer.tag(id, &before, a, live)?;
            for later in layers.iter().skip(index + 1) {
                let mut same = vec![0.; later.width()?];
                tag = later.cross(&tag, &mut same, a, live)?;
                for (j, p) in same.into_iter().enumerate() {
                    if !(p > 0. && p <= 0.5 + 1e-12) {
                        return Err(Numeric);
                    }
                    tails.push((i, later.start + j, p, 1. - p));
                }
            }
        }
        before = full;
    }
    if tails.is_empty() {
        return Err(Invalid);
    }
    Ok((log, tails))
}
