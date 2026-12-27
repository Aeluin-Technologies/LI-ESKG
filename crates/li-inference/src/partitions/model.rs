//! Close each factor at its last observed coordinate, exactly once.

use std::collections::BTreeSet;

use super::{Effect, Pattern, Problem, SolveError, live};

pub(super) struct Layer<'a> {
    equal: Vec<(usize, bool)>,
    edges: Vec<(usize, f64)>,
    patterns: Vec<&'a Pattern>,
    prior: f64,
    registered: Option<&'a dyn crate::registry::PartitionPrior>,
    pub cost: usize,
    pub ceiling: f64,
}

fn edge(
    a: usize,
    b: usize,
    size: usize,
) -> Result<(usize, usize), SolveError> {
    if a == b || a.max(b) >= size {
        return Err(SolveError::Invalid);
    }
    Ok((a.min(b), a.max(b)))
}

fn validate(pattern: &Pattern, size: usize) -> Result<usize, SolveError> {
    if !(2..=16).contains(&pattern.axes.len()) ||
        pattern.labels.len() != pattern.axes.len() ||
        matches!(pattern.effect, Effect::Energy(v) if !v.is_finite())
    {
        return Err(SolveError::Invalid);
    }
    let mut axes = BTreeSet::new();
    let mut next = 0;
    for (&axis, &label) in pattern.axes.iter().zip(&pattern.labels) {
        if axis >= size || !axes.insert(axis) || label > next {
            return Err(SolveError::Invalid);
        }
        next += usize::from(label == next);
    }
    axes.last().copied().ok_or(SolveError::Invalid)
}

pub(super) fn compile<'a>(
    problem: &'a Problem,
    registered: Option<&'a dyn crate::registry::PartitionPrior>,
    check: &impl Fn() -> bool,
) -> Result<Vec<Layer<'a>>, SolveError> {
    let n = problem.size;
    if !(1..=256).contains(&n) || !problem.log_block_weight.is_finite() {
        return Err(SolveError::Invalid);
    }
    if problem.pairs.len() > n * (n - 1) / 2 ||
        problem.must_link.len() > n * (n - 1) / 2 ||
        problem.cannot_link.len() > n * (n - 1) / 2 ||
        problem.patterns.len() > 4096
    {
        return Err(SolveError::Invalid);
    }
    let mut layers: Vec<_> = (0..n)
        .map(|i| Layer {
            equal: Vec::new(),
            edges: Vec::new(),
            patterns: Vec::new(),
            prior: problem.log_block_weight,
            registered,
            cost: i + 1 + if registered.is_some() { i + 1 } else { 0 },
            // Conditional EP / ordered increments have probability at most
            // one up to rounding. Geometric ratios are at most 4295 * 256.
            ceiling: registered.map_or(
                problem.log_block_weight.max(0.),
                |law| {
                    if law.properties().microclustering {
                        14.0
                    } else {
                        1e-12
                    }
                },
            ),
        })
        .collect();
    for (links, require) in
        [(&problem.must_link, true), (&problem.cannot_link, false)]
    {
        let mut seen = BTreeSet::new();
        for &(a, b) in links {
            live(check)?;
            let (i, j) = edge(a, b, n)?;
            if !seen.insert((i, j)) {
                return Err(SolveError::Invalid);
            }
            let layer = layers.get_mut(j).ok_or(SolveError::Invalid)?;
            layer.equal.push((i, require));
            layer.cost += 1;
        }
    }
    let mut seen = BTreeSet::new();
    for &(a, b, energy) in &problem.pairs {
        live(check)?;
        let (i, j) = edge(a, b, n)?;
        if !seen.insert((i, j)) || !energy.is_finite() {
            return Err(SolveError::Invalid);
        }
        let layer = layers.get_mut(j).ok_or(SolveError::Invalid)?;
        layer.edges.push((i, energy));
        layer.cost += 1;
        layer.ceiling += energy.max(0.0);
    }
    for pattern in &problem.patterns {
        live(check)?;
        let last = validate(pattern, n)?;
        let layer = layers.get_mut(last).ok_or(SolveError::Invalid)?;
        layer.patterns.push(pattern);
        layer.cost += pattern.axes.len().pow(2);
        if let Effect::Energy(energy) = pattern.effect {
            layer.ceiling += energy.max(0.0);
        }
    }
    check_precision(&layers)?;
    Ok(layers)
}

/// Bound absolute rounding error in every centered log weight before
/// traversal. This includes pruned worlds and terms that may cancel.
/// Each coefficient passes through at most one layer, the prefix additions
/// and the final peak subtraction. For depth d <= 4608, the usual binary64
/// summation bound gamma(d) <= d * EPSILON. Centering uses two world scores.
fn check_precision(layers: &[Layer<'_>]) -> Result<(), SolveError> {
    let mut magnitude = 0.0;
    let mut longest = 0;
    for layer in layers {
        let edges = layer.edges.iter().map(|&(_, energy)| energy);
        let patterns =
            layer.patterns.iter().filter_map(|rule| match rule.effect {
                Effect::Energy(energy) => Some(energy),
                Effect::Forbid => None,
            });
        let mut additions = 0;
        // Even the least likely ordered predecessor has weight >=
        // 1e-10 / (1 + 255 * 1e5). Bound all registered log increments.
        magnitude = (magnitude +
            if layer.registered.is_some() {
                41.0
            } else {
                layer.prior.abs()
            })
        .next_up();
        for energy in edges.chain(patterns) {
            magnitude = (magnitude + energy.abs()).next_up();
            additions += 1;
        }
        longest = longest.max(additions);
    }
    let depth = u32::try_from(longest + layers.len() + 1)
        .map_err(|_| SolveError::Numeric)?;
    let bound =
        (magnitude * (2.0 * f64::from(depth) * f64::EPSILON)).next_up();
    if bound > 1e-10 {
        return Err(SolveError::Numeric);
    }
    Ok(())
}

fn label(
    prefix: &[usize],
    next: usize,
    axis: usize,
) -> Result<usize, SolveError> {
    if axis == prefix.len() {
        Ok(next)
    } else {
        prefix.get(axis).copied().ok_or(SolveError::Invalid)
    }
}

fn applies(
    pattern: &Pattern,
    prefix: &[usize],
    next: usize,
) -> Result<bool, SolveError> {
    let selected = pattern.axes.iter().zip(&pattern.labels);
    for (index, (&axis, &target)) in selected.clone().enumerate() {
        let value = label(prefix, next, axis)?;
        for (&other, &expected) in selected.clone().take(index) {
            if (value == label(prefix, next, other)?) != (target == expected) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

impl Layer<'_> {
    pub fn score(
        &self,
        prefix: &[usize],
        next: usize,
        blocks: usize,
    ) -> Result<Option<f64>, SolveError> {
        for &(i, require) in &self.equal {
            if (prefix.get(i) == Some(&next)) != require {
                return Ok(None);
            }
        }
        let mut score = match self.registered {
            Some(law) => law.step(prefix, blocks, next)?,
            None if next == blocks => self.prior,
            None => 0.0,
        };
        for &(i, energy) in &self.edges {
            if prefix.get(i) == Some(&next) {
                score += energy;
            }
        }
        for pattern in &self.patterns {
            if applies(pattern, prefix, next)? {
                match pattern.effect {
                    Effect::Forbid => return Ok(None),
                    Effect::Energy(energy) => score += energy,
                }
            }
        }
        Ok(Some(score))
    }
}
