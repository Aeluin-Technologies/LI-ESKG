//! Five disjoint assignment patterns shared by both arithmetic regimes.
use super::{Fallible, Numeric, agree, at, positive};

const ZERO: f64 = f64::NEG_INFINITY;

// A structural zero in log space arises from an impossible placement.
#[derive(Clone, Copy)]
pub(super) struct Weight<const LOG: bool>(pub(super) f64);

impl<const LOG: bool> Weight<LOG> {
    fn plus(self, other: Self) -> Self {
        if !LOG {
            return Self(self.0 + other.0);
        }
        if self.0 == ZERO {
            return other;
        }
        if other.0 == ZERO {
            return self;
        }
        Self(self.0.max(other.0) + (-(self.0 - other.0).abs()).exp().ln_1p())
    }

    fn times(self, other: Self) -> Self {
        Self(if LOG {
            self.0 + other.0
        } else {
            self.0 * other.0
        })
    }

    fn zero() -> Self {
        Self(if LOG { ZERO } else { 0. })
    }
}

pub(super) struct Placements<const LOG: bool> {
    none: Weight<LOG>,
    left: Weight<LOG>,
    right: Weight<LOG>,
    same: Weight<LOG>,
    apart: Weight<LOG>,
    count: usize,
}

impl<const LOG: bool> Placements<LOG> {
    pub(super) fn empty() -> Self {
        Self {
            none: Weight(if LOG { 0. } else { 1. }),
            left: Weight::zero(),
            right: Weight::zero(),
            same: Weight::zero(),
            apart: Weight::zero(),
            count: 0,
        }
    }

    pub(super) fn extend(&mut self, values: [f64; 4]) {
        let [g, x, y, z] = values.map(Weight::<LOG>);
        self.apart = self
            .apart
            .times(g)
            .plus(self.left.times(y))
            .plus(self.right.times(x));
        self.same = self.same.times(g).plus(self.none.times(z));
        self.right = self.right.times(g).plus(self.none.times(y));
        self.left = self.left.times(g).plus(self.none.times(x));
        self.none = self.none.times(g);
        self.count += 1;
    }

    pub(super) fn finish(
        self,
        births: &[f64],
        fresh: [f64; 3],
        factor: f64,
        total: &mut Mixture<LOG>,
    ) -> Fallible<()> {
        let [a, b, c] = [
            at(births, self.count)?,
            at(births, self.count + 1)?,
            at(births, self.count + 2)?,
        ]
        .map(Weight::<LOG>);
        let [u, v, w] = fresh.map(Weight::<LOG>);
        let same = a.times(self.same).plus(b.times(self.none).times(w));
        let one = self.left.times(v).plus(self.right.times(u));
        let apart = a
            .times(self.apart)
            .plus(b.times(one))
            .plus(c.times(self.none).times(u).times(v));
        total.same = total.same.plus(same.times(Weight(factor)));
        total.apart = total.apart.plus(apart.times(Weight(factor)));
        Ok(())
    }
}

pub(super) struct Mixture<const LOG: bool> {
    same: Weight<LOG>,
    apart: Weight<LOG>,
}

impl<const LOG: bool> Mixture<LOG> {
    pub(super) fn empty() -> Self {
        Self {
            same: Weight::zero(),
            apart: Weight::zero(),
        }
    }

    pub(super) fn probabilities(self) -> Fallible<(f64, f64)> {
        let (mut x, mut y) = (self.same.0, self.apart.0);
        if LOG {
            if !x.is_finite() || !y.is_finite() {
                return Err(Numeric);
            }
            let max = x.max(y);
            x = (x - max).exp();
            y = (y - max).exp();
        }
        let total = positive(x + y)?;
        let p = positive(x / total)?;
        let q = positive(y / total)?;
        if p > 1. || q > 1. {
            return Err(Numeric);
        }
        agree(p + q, 1.)?;
        Ok((p, q))
    }
}
