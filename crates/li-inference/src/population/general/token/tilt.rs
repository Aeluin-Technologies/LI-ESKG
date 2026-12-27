//! Directional training proxies and parent-specific likelihood normalization.
use super::background::{Mass, relation};
use super::{
    Arm, Design, Fallible, Invalid, Numeric, Problem, Report, Strength, at,
    at_mut, check, positive,
};

const SKIP: usize = 4;
type Table = [[f64; 5]; 5];

fn levels(parent: &Report, child: &Report) -> [usize; 2] {
    let mut pair = [SKIP; 2];
    for ((h, x), level) in parent.iter().zip(child).zip(&mut pair) {
        if let (Some(a), Some(b)) = (h, x) {
            *level = relation(a, b);
        }
    }
    pair
}

fn table(class: &[Mass; 4], total: usize, arm: Arm) -> Fallible<Table> {
    let denominator = (total + 16) as f64;
    let mut joint = [[0.; 4]; 4];
    let (mut a, mut b) = ([0.; 4], [0.; 4]);
    for (i, (row, counts)) in joint.iter_mut().zip(class).enumerate() {
        for (j, (x, y)) in row.iter_mut().zip(counts).enumerate() {
            *x = (y + 1.) / denominator;
            *at_mut(&mut a, i)? += *x;
            *at_mut(&mut b, j)? += *x;
        }
    }
    if (a.iter().sum::<f64>() - 1.).abs() >= 1e-12 ||
        (b.iter().sum::<f64>() - 1.).abs() >= 1e-12
    {
        return Err(Numeric);
    }
    let marginal = |p: &Mass, i: usize| -> Fallible<f64> {
        if i == SKIP {
            Ok(1.)
        } else if arm == Arm::Equality && i != 3 {
            Ok(at(p, 0)? + at(p, 1)? + at(p, 2)?)
        } else {
            at(p, i)
        }
    };
    let mut output = [[0.; 5]; 5];
    for (i, row) in output.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            let product = marginal(&a, i)? * marginal(&b, j)?;
            *v = if arm == Arm::Joint && i != SKIP && j != SKIP {
                (product + at(&at(&joint, i)?, j)?) * 0.5
            } else {
                product
            };
        }
    }
    Ok(output)
}

pub(super) struct Tilt {
    scores: Table,
    pub(super) linked: usize,
    pub(super) unlinked: usize,
}

impl Tilt {
    pub(super) fn fit(
        p: &Problem<'_>,
        strength: Strength,
        live: &impl Fn() -> bool,
    ) -> Fallible<Self> {
        let mut same = [[0.; 4]; 4];
        let mut other = [[0.; 4]; 4];
        let (mut linked, mut unlinked) = (0, 0);
        for (i, x) in p.training.iter().enumerate() {
            check(live)?;
            if x.iter().any(Option::is_none) {
                continue;
            }
            for (j, y) in p.training.iter().enumerate().take(i) {
                check(live)?;
                if y.iter().any(Option::is_none) {
                    continue;
                }
                if let Design::Cross(sources) = p.design &&
                    at(sources, i)? == at(sources, j)?
                {
                    continue;
                }
                let counts = if at(p.groups, i)? == at(p.groups, j)? {
                    linked += 1;
                    &mut same
                } else {
                    unlinked += 1;
                    &mut other
                };
                for [a, b] in [levels(x, y), levels(y, x)] {
                    *at_mut(at_mut(counts, a)?, b)? += 0.5;
                }
            }
        }
        if linked == 0 || unlinked == 0 {
            return Err(Invalid);
        }
        let mut scores = table(&same, linked, p.arm)?;
        let reference = table(&other, unlinked, p.arm)?;
        for (a, b) in
            scores.iter_mut().flatten().zip(reference.iter().flatten())
        {
            *a = strength.apply(positive(*a / b)?)?;
        }
        Ok(Self {
            scores,
            linked,
            unlinked,
        })
    }

    /// Contract one field at a time. Never multiply two rare event masses.
    pub(super) fn prepare(
        &self,
        pair: [Option<Mass>; 2],
    ) -> Fallible<[f64; 4]> {
        let [left, right] = pair;
        let mut constants = [0.; 4];
        for (mask, entry) in constants.iter_mut().enumerate() {
            let mut total = 0.;
            for (i, row) in self.scores.iter().enumerate() {
                let u = weight(left.as_ref(), mask & 1 != 0, i)?;
                if u == 0. {
                    continue;
                }
                let mut inner = 0.;
                for (j, &score) in row.iter().enumerate() {
                    inner += score * weight(right.as_ref(), mask & 2 != 0, j)?;
                }
                total += u * positive(inner)?;
            }
            *entry = positive(total)?;
        }
        Ok(constants)
    }

    pub(super) fn ratio(
        &self,
        h: &Report,
        x: &Report,
        constants: &[f64; 4],
    ) -> Fallible<f64> {
        let [a, b] = levels(h, x);
        let mask = usize::from(a != SKIP) + 2 * usize::from(b != SKIP);
        positive(at(&at(&self.scores, a)?, b)? / at(constants, mask)?)
    }
}

fn weight(mass: Option<&Mass>, active: bool, index: usize) -> Fallible<f64> {
    if active && let Some(v) = mass {
        if index == SKIP { Ok(0.) } else { at(v, index) }
    } else {
        Ok(if index == SKIP { 1. } else { 0. })
    }
}
