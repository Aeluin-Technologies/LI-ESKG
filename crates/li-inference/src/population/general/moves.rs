//! Anchored reversible transitions at fixed global scenario.
use super::{
    Fallible, Invalid, Law, Method, Numeric, Rates, Request, Run, Stream, at,
    log_prior,
};

fn coordinate(rng: &mut Stream, n: usize) -> usize {
    (rng.uniform() * n as f64) as usize
}

fn anchors(
    r: &Request<'_>,
    n: usize,
    rng: &mut Stream,
) -> Fallible<(usize, usize)> {
    if r.method == Method::GuidedSplit &&
        !r.guides.is_empty() &&
        rng.uniform() < 0.8
    {
        return at(r.guides, coordinate(rng, r.guides.len()));
    }
    let i = coordinate(rng, n);
    let j = coordinate(rng, n - 1);
    Ok((i, j + usize::from(j >= i)))
}

fn acceptance(delta: f64, split: bool, size: usize) -> Fallible<f64> {
    let penalty =
        size.checked_sub(2).ok_or(Invalid)? as f64 * std::f64::consts::LN_2;
    let ratio = delta + if split { penalty } else { -penalty };
    if !ratio.is_finite() {
        return Err(Numeric);
    }
    Ok(ratio.min(0.))
}

pub(super) fn attempt(
    law: &Law,
    t: usize,
    rates: &Rates,
    r: &Request<'_>,
    labels: &mut Vec<usize>,
    run: &mut Run,
    rng: &mut Stream,
) -> Fallible<()> {
    let (a, b) = anchors(r, labels.len(), rng)?;
    let (left, right) = (at(labels, a)?, at(labels, b)?);
    let split = left == right;
    let mut next = labels.clone();
    let mut size = 0;
    if split {
        run.proposed_splits += 1;
        let free = (0..labels.len())
            .find(|s| !labels.contains(s))
            .ok_or(Invalid)?;
        for (i, s) in next.iter_mut().enumerate() {
            if *s == left {
                size += 1;
                if i == b || (i != a && rng.uniform() < 0.5) {
                    *s = free
                }
            }
        }
    } else {
        run.proposed_merges += 1;
        for s in &mut next {
            if *s == left || *s == right {
                size += 1;
                *s = left
            }
        }
    }
    let target = |w: &[usize]| -> Fallible<f64> {
        Ok(log_prior(w, rates)? +
            law.centered_world(t, w).map_err(|_| Numeric)?)
    };
    let log_accept =
        acceptance(target(&next)? - target(labels)?, split, size)?;
    if (1. - rng.uniform()).ln() <= log_accept {
        *labels = next;
        if split {
            run.accepted_splits += 1
        } else {
            run.accepted_merges += 1
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flux_for_every_anchored_split() -> Fallible<()> {
        for size in 2..=8 {
            let proposals = 1usize << (size - 2);
            for mask in 0..proposals {
                for delta in [-8., -1., 0., 1., 8.] {
                    let delta = delta + mask.count_ones() as f64;
                    let f = acceptance(delta, true, size)?.exp() /
                        proposals as f64;
                    let b =
                        delta.exp() * acceptance(-delta, false, size)?.exp();
                    assert!((f - b).abs() < 1e-12);
                }
            }
        }
        Ok(())
    }
}
