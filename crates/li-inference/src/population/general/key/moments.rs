//! Forward marked moments and conditional backward expectations for K1.
use super::weights::{Summary, normalize};
use super::{Audit, Fallible, Group, Invalid, Numeric, at, at_mut, check};

type Pair = (usize, usize, f64, f64);

#[derive(Clone, Copy, Default)]
struct Future {
    inv: f64,
    scale: f64,
    fresh: f64,
    mean: f64,
    second: f64,
}

impl Future {
    fn add(&mut self, w: f64, rhs: Self, excess: f64, audit: &mut Audit) {
        self.inv += audit.product(w, rhs.inv);
        self.scale += audit.product(w, rhs.scale);
        self.fresh += audit.product(w, rhs.fresh + excess * rhs.scale);
        self.mean += audit.product(w, rhs.mean);
        self.second += audit.product(w, rhs.second);
    }
}

#[derive(Clone, Copy)]
struct Marks {
    count: f64,
    fresh: f64,
    size: f64,
    excess: f64,
}
impl Group {
    fn marks(self, m: usize) -> Marks {
        let count = m as f64;
        let size = match self.alpha {
            Some(alpha) if m > 0 => 1. + (count - 1.) / (1. + alpha),
            _ => 1.,
        };
        Marks {
            count,
            fresh: (self.size - m) as f64 / self.size as f64,
            size,
            excess: count * (size - 1.),
        }
    }
}

struct Layer {
    group: Group,
    marks: Vec<Marks>,
    probability: Vec<Vec<f64>>,
    after: Vec<Future>,
}

fn backward(
    groups: &[Group],
    terminal: Vec<Summary>,
    audit: &mut Audit,
    live: &impl Fn() -> bool,
) -> Fallible<(Summary, Vec<Layer>)> {
    let n = terminal.len() - 1;
    let mut scores = Vec::with_capacity(n + 1);
    let mut after = Vec::with_capacity(n + 1);
    for (m, [score, mean, second]) in terminal.into_iter().enumerate() {
        let d = (n + m) as f64;
        scores.push(score);
        after.push(Future {
            inv: 1. / d,
            scale: 1. / (d * (d + 1.)),
            // The sum of squared sizes includes the diagonal m.
            // Off-diagonal terms enter once through the excess moments.
            fresh: (d + m as f64) / (d * (d + 1.)),
            mean,
            second,
        });
    }
    let mut layers = Vec::with_capacity(groups.len());
    for &group in groups.iter().rev() {
        let terms = group.coefficients();
        let marks: Vec<_> = (0..=group.size).map(|m| group.marks(m)).collect();
        let mut before = Vec::new();
        let mut prefix = Vec::new();
        let mut probability = Vec::new();
        for (start, window) in scores.windows(terms.len()).enumerate() {
            if start.is_multiple_of(32) {
                check(live)?;
            }
            let mut row: Vec<_> =
                window.iter().zip(&terms).map(|(x, y)| x + y).collect();
            prefix.push(normalize(&mut row, audit)?);
            let mut future = Future::default();
            for ((&w, mark), &suffix) in
                row.iter().zip(&marks).zip(after.iter().skip(start))
            {
                future.add(w, suffix, mark.excess, audit);
            }
            before.push(future);
            probability.push(row);
        }
        layers.push(Layer {
            group,
            marks,
            probability,
            after,
        });
        after = before;
        scores = prefix;
    }
    layers.reverse();
    let result = at(&after, 0)?;
    Ok(([at(&scores, 0)?, result.mean, result.second], layers))
}

// Prefix probabilities and weighted ordered co-seating counts. For a
// previously tagged group these carry only the fresh endpoints. Marked
// endpoints carry their expected table size in retained_size instead.
#[derive(Clone, Copy, Default)]
struct Prefix {
    mass: f64,
    excess: f64,
    retained_size: f64,
}

impl Prefix {
    fn advance(
        &mut self,
        past: Self,
        marks: Marks,
        w: f64,
        audit: &mut Audit,
    ) {
        self.mass += audit.product(w, past.mass);
        let current = audit.product(past.mass, marks.excess);
        self.excess += audit.product(w, past.excess + current);
        self.retained_size += audit.product(w, past.retained_size);
    }
}

#[derive(Default)]
struct Diagonal {
    same: f64,
    different: f64,
}
impl Diagonal {
    fn add(
        &mut self,
        group: Group,
        past: Prefix,
        marks: Marks,
        next: Future,
        audit: &mut Audit,
    ) {
        let k = group.size as f64;
        let m = marks.count;
        let denominator = k * (k - 1.);
        let rr = m * (m - 1.) / denominator;
        let one = 2. * m * (k - m) / denominator;
        let ff = (k - m) * (k - m - 1.) / denominator;
        let (link, split) = match group.alpha {
            Some(a) => (1. / (1. + a), a / (1. + a)),
            None => (0., 1.),
        };
        let single = marks.size * next.inv;
        let both = next.fresh + marks.excess * next.scale;
        let prior = audit.product(past.excess, next.scale);
        self.same += audit
            .product(past.mass, rr * link + one * single + ff * both) +
            audit.product(ff, prior);
        self.different += audit.product(
            past.mass,
            rr * split + one * (1. - single) + ff * (1. - both),
        ) - audit.product(ff, prior);
    }

    fn result(self) -> Fallible<(f64, f64)> {
        let total = self.same + self.different;
        if !(self.same > 0. &&
            self.different > 0. &&
            (total - 1.).abs() < 1e-10)
        {
            return Err(Numeric);
        }
        Ok((self.same / total, self.different / total))
    }
}

impl Layer {
    fn first(
        &self,
        before: &[Prefix],
        audit: &mut Audit,
        live: &impl Fn() -> bool,
    ) -> Fallible<(Vec<Prefix>, Vec<Prefix>, Diagonal)> {
        let mut full = vec![Prefix::default(); self.after.len()];
        let mut tag = full.clone();
        let mut diagonal = Diagonal::default();
        for (i, (&past, row)) in
            before.iter().zip(&self.probability).enumerate()
        {
            if i.is_multiple_of(32) {
                check(live)?;
            }
            for (m, (&w, &marks)) in row.iter().zip(&self.marks).enumerate() {
                let j = i + m;
                let mut flow = Prefix::default();
                flow.advance(past, marks, w, audit);
                let out = at_mut(&mut full, j)?;
                out.mass += flow.mass;
                out.excess += flow.excess;
                let tagged = at_mut(&mut tag, j)?;
                tagged.mass += audit.product(flow.mass, marks.fresh);
                tagged.excess += audit.product(flow.excess, marks.fresh);
                tagged.retained_size += audit.product(
                    flow.mass,
                    marks.count / self.group.size as f64 * marks.size,
                );
                if self.group.size > 1 {
                    let weighted = Prefix {
                        mass: flow.mass,
                        excess: audit.product(w, past.excess),
                        retained_size: 0.,
                    };
                    diagonal.add(
                        self.group,
                        weighted,
                        marks,
                        at(&self.after, j)?,
                        audit,
                    );
                }
            }
        }
        let total = full.iter().map(|p| p.mass).sum::<f64>();
        if !total.is_finite() || (total - 1.).abs() >= 1e-10 {
            return Err(Numeric);
        }
        Ok((full, tag, diagonal))
    }

    fn cross(
        &self,
        before: &[Prefix],
        audit: &mut Audit,
        live: &impl Fn() -> bool,
    ) -> Fallible<(Vec<Prefix>, f64)> {
        let mut updated = vec![Prefix::default(); self.after.len()];
        let mut same = 0.;
        check(live)?;
        for (i, (&past, row)) in
            before.iter().zip(&self.probability).enumerate()
        {
            if i.is_multiple_of(64) {
                check(live)?;
            }
            for (m, (&w, &marks)) in row.iter().zip(&self.marks).enumerate() {
                let j = i + m;
                let future = at(&self.after, j)?;
                let mut flow = Prefix::default();
                flow.advance(past, marks, w, audit);
                let out = at_mut(&mut updated, j)?;
                out.mass += flow.mass;
                out.excess += flow.excess;
                out.retained_size += flow.retained_size;
                // Two marked endpoints from distinct groups are incompatible.
                let one = audit.product(flow.retained_size, marks.fresh) +
                    audit.product(
                        flow.mass,
                        marks.count / self.group.size as f64 * marks.size,
                    );
                let both = audit.product(flow.mass, future.fresh) +
                    audit.product(flow.excess, future.scale);
                same += audit.product(one, future.inv) +
                    audit.product(marks.fresh, both);
            }
        }
        if !(same > 0. && same <= 0.5 + 1e-12) {
            return Err(Numeric);
        }
        Ok((updated, same))
    }
}

pub(super) fn eliminate(
    groups: &[Group],
    terminal: Vec<Summary>,
    audit: &mut Audit,
    live: &impl Fn() -> bool,
) -> Fallible<(Summary, Vec<Pair>)> {
    let (result, layers) = backward(groups, terminal, audit, live)?;
    let mut prefix = vec![Prefix {
        mass: 1.,
        ..Default::default()
    }];
    let mut tails = Vec::with_capacity(layers.len() * (layers.len() + 1) / 2);
    for (i, layer) in layers.iter().enumerate() {
        let (next, mut tag, diagonal) = layer.first(&prefix, audit, live)?;
        prefix = next;
        if layer.group.size > 1 {
            let (p, q) = diagonal.result()?;
            tails.push((i, i, p, q));
        }
        for (j, other) in layers.iter().enumerate().skip(i + 1) {
            let (new, p) = other.cross(&tag, audit, live)?;
            tag = new;
            tails.push((i, j, p, 1. - p));
        }
    }
    if tails.is_empty() {
        return Err(Invalid);
    }
    Ok((result, tails))
}
