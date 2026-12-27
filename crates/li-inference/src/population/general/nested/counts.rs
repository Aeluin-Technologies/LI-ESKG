//! Training likelihood ratios and two levels of retention polynomials.
use std::collections::BTreeMap;

use super::marks::{Arrival, Marks, Pair, Seated, Side, Single, Waiting};
use super::{
    Audit, Channel, Fallible, Invalid, Leaf, Parent, Problem, at, check,
};

#[derive(Default)]
struct Block {
    coarse: f64,
    fine: BTreeMap<usize, f64>,
}

// For a latent parent, all of its reports gain the coarse factor.
// For a latent child, reports of that child gain an additional factor.
// The all-redraw term accounts for every omitted latent state.
pub(super) fn training(
    p: &Problem<'_, impl Channel>,
    audit: &mut Audit,
    live: &impl Fn() -> bool,
) -> Fallible<f64> {
    let (rates, c) = p.cell.rates();
    let mut labels = BTreeMap::<usize, BTreeMap<usize, Block>>::new();
    let mut log = 0.;
    for ((&h, &s), &id) in p.training.iter().zip(p.train_sources).zip(p.labels)
    {
        let j = at(p.parent, h)?;
        let f = at(&rates, s)?;
        let redraw = (1. - f) * (1. - c);
        let partial = (1. - f) * c / at(p.coarse, j)?;
        let group = labels.entry(id).or_default().entry(j).or_default();
        log += redraw.ln();
        group.coarse += (partial / redraw).ln_1p();
        *group.fine.entry(h).or_default() +=
            (f / at(p.fine, h)? / (redraw + partial)).ln_1p();
    }
    for parents in labels.into_values() {
        check(live)?;
        let mut terms = vec![0.];
        for (j, g) in parents {
            if g.coarse > 0. {
                terms.push(
                    at(p.coarse, j)?.ln() +
                        g.coarse +
                        (-(-g.coarse).exp_m1()).ln(),
                );
            }
            for (h, v) in g.fine {
                terms.push(
                    at(p.fine, h)?.ln() + g.coarse + v + (-(-v).exp_m1()).ln(),
                );
            }
        }
        log += audit.normalize(&mut terms)?;
    }
    Ok(log)
}

#[derive(Clone, Copy)]
struct Bernoulli {
    retained: f64,
    redrawn: f64,
}

impl Bernoulli {
    fn fine(f: f64) -> Self {
        Self {
            retained: f.ln(),
            redrawn: (-f).ln_1p(),
        }
    }

    fn either(f: f64, c: f64) -> Self {
        // For a unique parent, integrate the two retention events.
        // Subtracting their rounded sum from one loses the rare tail.
        Self {
            retained: (f + (1. - f) * c).ln(),
            redrawn: ((1. - f) * (1. - c)).ln(),
        }
    }
}

fn binomial(n: usize, r: Bernoulli) -> Vec<f64> {
    let mut out = Vec::with_capacity(n + 1);
    let mut choose = 0.;
    for m in 0..=n {
        if m > 0 {
            choose += ((n + 1 - m) as f64 / m as f64).ln();
        }
        out.push(choose + m as f64 * r.retained + (n - m) as f64 * r.redrawn);
    }
    out
}

#[derive(Clone, Copy)]
struct Draw {
    all: f64,
    seated: f64,
}
impl Draw {
    fn both(self, rhs: Self, same_class: bool) -> (f64, f64, f64) {
        let u = self.all - self.seated;
        let v = rhs.all - rhs.seated;
        if same_class {
            if self.all < 2. {
                return (0., 0., 0.);
            }
            let d = self.all * (self.all - 1.);
            (
                self.seated * (self.seated - 1.) / d,
                2. * u * self.seated / d,
                u * (u - 1.) / d,
            )
        } else {
            let d = self.all * rhs.all;
            (
                self.seated * rhs.seated / d,
                (u * rhs.seated + v * self.seated) / d,
                u * v / d,
            )
        }
    }
}

fn fine(
    leaf: &Leaf,
    rates: [Bernoulli; 2],
    audit: &mut Audit,
    live: &impl Fn() -> bool,
) -> Fallible<Vec<Marks>> {
    let mut tags = leaf.rows.iter();
    let (&first, left) = tags.next().ok_or(Invalid)?;
    let k = left.len();
    let x = binomial(k, at(&rates, first)?);
    let (h, y) = match tags.next() {
        None => (0, vec![0.]),
        Some((&s, rows)) => (rows.len(), binomial(rows.len(), at(&rates, s)?)),
    };
    let width = leaf.rows.len();
    let (p, q) = match leaf.alpha {
        None => (0., 1.),
        Some(a) => (1. / (1. + a), a / (1. + a)),
    };
    let mut rising = 0.;
    let mut out = Vec::with_capacity(k + h + 1);
    for m in 0..=k + h {
        if m.is_multiple_of(16) {
            check(live)?;
        }
        let f = m as f64;
        if m > 0 &&
            let Some(a) = leaf.alpha
        {
            rising += ((f - 1.) / a).ln_1p();
        }
        let start = m.saturating_sub(h);
        let mut terms = Vec::new();
        for i in start..=k.min(m) {
            terms.push(at(&x, i)? + at(&y, m - i)?);
        }
        let log = audit.normalize(&mut terms)? + rising;
        let mut row = Marks::empty(log, width);
        row.together = f * (f - 1.) * p;
        row.apart = f * (f - 1.) * q;
        let size = 1. + f64::max(f - 1., 0.) * p;
        let outside = f64::max(f - 1., 0.) * q;
        for (i, w) in (start..).zip(terms) {
            let counts = [
                Draw {
                    all: k as f64,
                    seated: i as f64,
                },
                Draw {
                    all: h as f64,
                    seated: (m - i) as f64,
                },
            ];
            for (j, &tag) in counts.iter().take(width).enumerate() {
                let a = tag.seated / tag.all;
                let u = (tag.all - tag.seated) / tag.all;
                let single = Single {
                    wait: Waiting {
                        mass: u,
                        together: u * row.together,
                        apart: u * row.apart,
                    },
                    seated: Seated {
                        mass: a,
                        size: a * size,
                        outside: a * outside,
                    },
                };
                row.tags.get_mut(j).ok_or(Invalid)?.add(w, single, audit);
                for (z, &other) in
                    counts.iter().take(width).enumerate().skip(j)
                {
                    let (both, one, neither) = tag.both(other, j == z);
                    let pair = Pair {
                        linked: both * p,
                        split: both * q,
                        mixed: Seated {
                            mass: one,
                            size: one * size,
                            outside: one * outside,
                        },
                        free: Waiting {
                            mass: neither,
                            together: neither * row.together,
                            apart: neither * row.apart,
                        },
                    };
                    row.pair_mut(j, z)?.add(w, pair, audit);
                }
            }
        }
        out.push(row);
    }
    Ok(out)
}

fn combine(
    left: &[Marks],
    right: &[Marks],
    a: &mut Audit,
    live: &impl Fn() -> bool,
) -> Fallible<Vec<Marks>> {
    let offset = left.first().ok_or(Invalid)?.tags.len();
    let width = offset + right.first().ok_or(Invalid)?.tags.len();
    let mut out = Vec::with_capacity(left.len() + right.len() - 1);
    for m in 0..left.len() + right.len() - 1 {
        check(live)?;
        let start = (m + 1).saturating_sub(right.len());
        let mut terms = Vec::new();
        for (i, x) in left.iter().enumerate().take(m + 1).skip(start) {
            terms.push(x.log + right.get(m - i).ok_or(Invalid)?.log);
        }
        let mut joined = Marks::empty(a.normalize(&mut terms)?, width);
        for ((i, x), w) in left.iter().enumerate().skip(start).zip(terms) {
            let y = right.get(m - i).ok_or(Invalid)?;
            joined.join(
                Side {
                    marks: x,
                    count: i as f64,
                    offset: 0,
                },
                Side {
                    marks: y,
                    count: (m - i) as f64,
                    offset,
                },
                w,
                a,
                live,
            )?;
        }
        out.push(joined);
    }
    Ok(out)
}

pub(super) fn coarse(
    node: Parent,
    cell: impl Channel,
    a: &mut Audit,
    live: &impl Fn() -> bool,
) -> Fallible<Vec<Marks>> {
    let (rates, c) = cell.rates();
    let mut leaves = node.leaves.iter();
    let first = leaves.next().ok_or(Invalid)?;
    let Some(alpha) = node.alpha else {
        return fine(first, rates.map(|r| Bernoulli::either(r, c)), a, live);
    };
    let rates = rates.map(Bernoulli::fine);
    let mut table = fine(first, rates, a, live)?;
    for leaf in leaves {
        check(live)?;
        table = combine(&table, &fine(leaf, rates, a, live)?, a, live)?;
    }
    if c == 0. {
        return Ok(table);
    }
    let k = node.size;
    let width = node.width();
    // For l extra seats at this level, the rising correction equals
    // sum_{i=m}^{m+l-1} log(1+i/alpha). Build it without subtracting sums.
    let mut logs = Vec::with_capacity(k + 1);
    for (m, src) in table.iter().enumerate() {
        if m.is_multiple_of(16) {
            check(live)?;
        }
        let mut values = binomial(k - m, Bernoulli::fine(c));
        let mut log = src.log;
        for (l, x) in values.iter_mut().enumerate() {
            *x += log;
            log += (((m + l) as f64) / alpha).ln_1p();
        }
        logs.push(values);
    }
    let mut out = Vec::with_capacity(k + 1);
    for total in 0..=k {
        let mut terms = Vec::new();
        for (m, values) in logs.iter().take(total + 1).enumerate() {
            terms.push(at(values, total - m)?);
        }
        let mut row = Marks::empty(a.normalize(&mut terms)?, width);
        for (m, (w, src)) in terms.into_iter().zip(&table).enumerate() {
            if w == 0. {
                continue;
            }
            Arrival {
                alpha,
                seated: m as f64,
                incoming: (total - m) as f64,
                waiting: (k - m) as f64,
            }
            .apply(src, &mut row, w, a, live)?;
        }
        out.push(row);
    }
    Ok(out)
}
