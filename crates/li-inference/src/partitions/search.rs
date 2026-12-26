//! Bounded deterministic expansion of restricted growth strings.

use super::model::Layer;
use super::posterior::{Discarded, normalize};
use super::{Report, Search, SolveError, Status, live};

pub(super) struct Budget {
    pub spent: usize,
    pub tolerance: f64,
    remaining: usize,
    width: usize,
    prune: bool,
}

impl Budget {
    pub fn new(search: Search, size: usize) -> Result<Self, SolveError> {
        let capacity = 65_536.min(1_048_576 / size);
        let (remaining, width, tolerance, prune) = match search {
            Search::Exact { work } => (work, capacity, 0.0, false),
            Search::Beam {
                work,
                width,
                tolerance,
            } => {
                if !(1..=capacity).contains(&width) ||
                    !(0.0..1.0).contains(&tolerance)
                {
                    return Err(SolveError::Invalid);
                }
                (work, width, tolerance, true)
            },
        };
        Ok(Self {
            spent: 0,
            remaining,
            width,
            tolerance,
            prune,
        })
    }

    pub fn charge(&mut self, units: usize) -> bool {
        if let Some(remaining) = self.remaining.checked_sub(units) {
            self.remaining = remaining;
            self.spent += units;
            true
        } else {
            false
        }
    }

    pub fn empty(&self, status: Status) -> Report {
        Report {
            status,
            partitions: Vec::new(),
            marginals: Vec::new(),
            omitted_mass_bound: 1.0,
            work: self.spent,
        }
    }
}

#[derive(Default)]
pub(super) struct Prefix {
    pub labels: Vec<usize>,
    pub score: f64,
    blocks: usize,
}

impl Prefix {
    fn extend(&self, label: usize, delta: f64) -> Result<Self, SolveError> {
        let score = self.score + delta;
        if !score.is_finite() {
            return Err(SolveError::Numeric);
        }
        let mut labels = Vec::new();
        labels
            .try_reserve_exact(self.labels.len() + 1)
            .map_err(|_| SolveError::Budget)?;
        labels.extend_from_slice(&self.labels);
        labels.push(label);
        Ok(Self {
            labels,
            score,
            blocks: self.blocks + usize::from(label == self.blocks),
        })
    }
}

fn prune(frontier: &mut Vec<Prefix>, width: usize, dropped: &mut Discarded) {
    if frontier.len() > width {
        frontier.select_nth_unstable_by(width, |a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.labels.cmp(&b.labels))
        });
        for prefix in frontier.drain(width..) {
            dropped.include(prefix.score);
        }
    }
}

pub(super) fn run(
    layers: &[Layer<'_>],
    budget: &mut Budget,
    check: &impl Fn() -> bool,
) -> Result<Report, SolveError> {
    let mut frontier = vec![Prefix::default()];
    let mut next = Vec::new();
    let mut discarded = Vec::new();
    for (depth, layer) in layers.iter().enumerate() {
        let mut dropped = Discarded::new(depth + 1);
        for prefix in frontier.drain(..) {
            for label in 0..=prefix.blocks {
                live(check)?;
                if !budget.charge(layer.cost) {
                    return Ok(budget.empty(Status::Truncated));
                }
                let Some(delta) = layer.score(
                    &prefix.labels,
                    label,
                    label == prefix.blocks,
                )?
                else {
                    continue;
                };
                if !budget.prune && next.len() == budget.width {
                    return Ok(budget.empty(Status::Truncated));
                }
                next.try_reserve(1).map_err(|_| SolveError::Budget)?;
                next.push(prefix.extend(label, delta)?);
                if budget.prune && next.len() == 2 * budget.width {
                    prune(&mut next, budget.width, &mut dropped);
                }
            }
        }
        if next.is_empty() {
            if discarded.is_empty() {
                return Err(SolveError::Infeasible);
            }
            return Ok(budget.empty(Status::Abstained));
        }
        prune(&mut next, budget.width, &mut dropped);
        if dropped.nonempty() {
            discarded.push(dropped);
        }
        std::mem::swap(&mut frontier, &mut next);
    }
    normalize(layers, frontier, discarded, budget, check)
}
