//! Joint probabilities and table moments for one or two distinguished
//! rows. Every expectation includes the mass of its seating status.
use super::{Audit, Fallible, Invalid, at, at_mut, check};

#[derive(Default, Clone, Copy)]
pub(super) struct Waiting {
    pub mass: f64,
    pub together: f64,
    pub apart: f64,
}

impl Waiting {
    fn outside(self, other: &Marks, cross: f64) -> Self {
        Self {
            mass: self.mass,
            together: self.together + self.mass * other.together,
            apart: self.apart + self.mass * (other.apart + cross),
        }
    }

    fn both(self, rhs: Self, cross: f64, a: &mut Audit) -> Self {
        Self {
            mass: a.product(self.mass, rhs.mass),
            together: a.product(self.together, rhs.mass) +
                a.product(self.mass, rhs.together),
            apart: a.product(self.apart, rhs.mass) +
                a.product(self.mass, rhs.apart) +
                a.product(cross * self.mass, rhs.mass),
        }
    }

    fn add(&mut self, w: f64, rhs: Self, a: &mut Audit) {
        self.mass += a.product(w, rhs.mass);
        self.together += a.product(w, rhs.together);
        self.apart += a.product(w, rhs.apart);
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct Seated {
    pub mass: f64,
    pub size: f64,
    pub outside: f64,
}

impl Seated {
    fn outside(self, other: f64) -> Self {
        Self {
            outside: self.outside + self.mass * other,
            ..self
        }
    }

    fn add(&mut self, w: f64, rhs: Self, a: &mut Audit) {
        self.mass += a.product(w, rhs.mass);
        self.size += a.product(w, rhs.size);
        self.outside += a.product(w, rhs.outside);
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct Single {
    pub wait: Waiting,
    pub seated: Seated,
}
impl Single {
    pub fn add(&mut self, w: f64, rhs: Self, a: &mut Audit) {
        self.wait.add(w, rhs.wait, a);
        self.seated.add(w, rhs.seated, a);
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct Pair {
    pub linked: f64,
    pub split: f64,
    pub mixed: Seated,
    pub free: Waiting,
}

impl Pair {
    pub fn add(&mut self, w: f64, rhs: Self, a: &mut Audit) {
        self.linked += a.product(w, rhs.linked);
        self.split += a.product(w, rhs.split);
        self.mixed.add(w, rhs.mixed, a);
        self.free.add(w, rhs.free, a);
    }
}

#[derive(Default)]
pub(super) struct Marks {
    pub log: f64,
    pub together: f64,
    pub apart: f64,
    pub tags: Vec<Single>,
    pub pairs: Vec<Pair>,
}

impl Marks {
    pub fn empty(log: f64, width: usize) -> Self {
        Self {
            log,
            tags: vec![Single::default(); width],
            pairs: vec![Pair::default(); width * width],
            ..Self::default()
        }
    }

    pub fn pair(&self, i: usize, j: usize) -> Fallible<Pair> {
        at(&self.pairs, i * self.tags.len() + j)
    }

    pub fn pair_mut(&mut self, i: usize, j: usize) -> Fallible<&mut Pair> {
        at_mut(&mut self.pairs, i * self.tags.len() + j)
    }
}

pub(super) struct Side<'a> {
    pub marks: &'a Marks,
    pub count: f64,
    pub offset: usize,
}

impl Marks {
    // Tables on opposite sides have different fine keys. The cross count
    // is ordered and belongs in the separation statistic only.
    pub fn join(
        &mut self,
        left: Side<'_>,
        right: Side<'_>,
        w: f64,
        a: &mut Audit,
        live: &impl Fn() -> bool,
    ) -> Fallible<()> {
        let cross = 2. * left.count * right.count;
        self.together +=
            a.product(w, left.marks.together + right.marks.together);
        self.apart +=
            a.product(w, left.marks.apart + right.marks.apart + cross);
        for (here, there) in [(&left, &right), (&right, &left)] {
            for (i, s) in here.marks.tags.iter().enumerate() {
                if i.is_multiple_of(16) {
                    check(live)?;
                }
                let dest = i + here.offset;
                let shifted = Single {
                    wait: s.wait.outside(there.marks, cross),
                    seated: s.seated.outside(there.count),
                };
                self.tags.get_mut(dest).ok_or(Invalid)?.add(w, shifted, a);
                for j in i..here.marks.tags.len() {
                    let p = here.marks.pair(i, j)?;
                    let next = Pair {
                        free: p.free.outside(there.marks, cross),
                        mixed: p.mixed.outside(there.count),
                        ..p
                    };
                    self.pair_mut(dest, j + here.offset)?.add(w, next, a);
                }
            }
        }
        for (i, s) in left.marks.tags.iter().enumerate() {
            for (j, t) in right.marks.tags.iter().enumerate() {
                let mut p = Pair {
                    split: a.product(s.seated.mass, t.seated.mass),
                    free: s.wait.both(t.wait, cross, a),
                    ..Pair::default()
                };
                p.mixed.add(t.wait.mass, s.seated.outside(right.count), a);
                p.mixed.add(s.wait.mass, t.seated.outside(left.count), a);
                self.pair_mut(i, j + right.offset)?.add(w, p, a);
            }
        }
        Ok(())
    }
}

// Arrivals choose uniformly from the rows still waiting at the coarse
// stage. At the fine stage this is true only within one source.
pub(super) struct Arrival {
    pub alpha: f64,
    pub seated: f64,
    pub incoming: f64,
    pub waiting: f64,
}

impl Arrival {
    fn rates(&self, w: Waiting) -> (f64, f64) {
        let m = self.seated;
        let d = m + self.alpha;
        if m == 0. {
            return (w.mass / (1. + d), w.mass * (d / (1. + d)));
        }
        (
            (w.mass * (d + m) + w.together) / (d * (d + 1.)),
            (w.mass * (self.alpha * (self.alpha + 2. * m)) + w.apart) /
                (d * (d + 1.)),
        )
    }

    fn pending(&self, w: Waiting) -> Waiting {
        let m = self.seated;
        let d = m + self.alpha;
        let l = self.incoming;
        let (p, q) = self.rates(w);
        Waiting {
            mass: w.mass,
            together: w.together +
                2. * l * (m * w.mass + w.together) / d +
                l * (l - 1.) * p,
            apart: w.apart +
                2. * l * (m * self.alpha * w.mass + w.apart) / d +
                l * (l - 1.) * q,
        }
    }

    fn old(&self, b: Seated) -> Seated {
        let d = self.alpha + self.seated;
        Seated {
            mass: b.mass,
            size: b.size * (1. + self.incoming / d),
            outside: b.outside +
                self.incoming * (self.alpha * b.mass + b.outside) / d,
        }
    }

    fn new_seat(&self, w: Waiting) -> Seated {
        let m = self.seated;
        let d = m + self.alpha;
        let other = self.incoming - 1.;
        let (p, q) = self.rates(w);
        // Include old tablemates of the arriving tag even for a single
        // arrival.
        Seated {
            mass: w.mass,
            size: w.mass + (m * w.mass + w.together) / d + other * p,
            outside: (self.alpha * m * w.mass + w.apart) / d + other * q,
        }
    }

    pub fn apply(
        &self,
        from: &Marks,
        to: &mut Marks,
        w: f64,
        a: &mut Audit,
        live: &impl Fn() -> bool,
    ) -> Fallible<()> {
        let l = self.incoming;
        let u = self.waiting;
        let d = self.seated + self.alpha;
        let total = self.pending(Waiting {
            mass: 1.,
            together: from.together,
            apart: from.apart,
        });
        to.together += a.product(w, total.together);
        to.apart += a.product(w, total.apart);
        let left = u - l;
        let keep = left / u.max(1.);
        let take = l / u.max(1.);
        let kept = a.product(w, keep);
        let taken = a.product(w, take);
        for (end, src) in to.tags.iter_mut().zip(&from.tags) {
            end.wait.add(kept, self.pending(src.wait), a);
            end.seated.add(w, self.old(src.seated), a);
            if l > 0. {
                end.seated.add(taken, self.new_seat(src.wait), a);
            }
        }
        let denom = (u * (u - 1.)).max(1.);
        let both = l * (l - 1.) / denom;
        let either = 2. * left * l / denom;
        let neither = left * (left - 1.) / denom;
        let one = a.product(w, either);
        let none = a.product(w, neither);
        for (i, (dest, src)) in
            to.pairs.iter_mut().zip(&from.pairs).enumerate()
        {
            if i.is_multiple_of(4096) {
                check(live)?;
            }
            let (p, q) = self.rates(src.free);
            dest.linked += a.product(
                w,
                src.linked + take * (src.mixed.size / d) + both * p,
            );
            dest.split += a.product(
                w,
                src.split +
                    take * ((self.alpha * src.mixed.mass +
                        src.mixed.outside) /
                        d) +
                    both * q,
            );
            dest.mixed.add(kept, self.old(src.mixed), a);
            if either > 0. {
                dest.mixed.add(one, self.new_seat(src.free), a);
            }
            dest.free.add(none, self.pending(src.free), a);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selection_weights_are_audited() -> Fallible<()> {
        let mut a = Audit::default();
        let tiny = f64::from_bits(1);
        let s = Arrival {
            alpha: 1.,
            seated: 0.,
            incoming: 1.,
            waiting: 2.,
        };
        s.apply(
            &Marks::empty(0., 1),
            &mut Marks::empty(0., 1),
            tiny,
            &mut a,
            &|| true,
        )?;
        assert_eq!(a.products, 2);
        let w = Waiting {
            mass: tiny,
            ..Waiting::default()
        };
        let _ = w.both(
            Waiting {
                mass: 0.5,
                ..Waiting::default()
            },
            0.,
            &mut a,
        );
        assert_eq!(a.products, 3);
        Ok(())
    }
    #[test]
    fn a_new_tag_can_join_an_old_table() {
        let step = Arrival {
            alpha: 1.,
            seated: 1.,
            incoming: 1.,
            waiting: 1.,
        };
        let b = step.new_seat(Waiting {
            mass: 1.,
            ..Waiting::default()
        });
        assert_eq!((b.size, b.outside), (1.5, 0.5));
    }
    #[test]
    fn separation_survives_tiny_concentration() {
        let step = Arrival {
            alpha: 1e-200,
            seated: 0.,
            incoming: 2.,
            waiting: 2.,
        };
        assert_eq!(
            step.rates(Waiting {
                mass: 1.,
                ..Waiting::default()
            })
            .1,
            1e-200
        );
    }
}
