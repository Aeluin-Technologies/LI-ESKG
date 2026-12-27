//! Log probabilities for the declared report alphabets.
use std::f64::consts::LN_2;

use super::types::Kind;
use super::{ChannelError, Value, plus};

/// Count positions whose removal yields x by finding the interval of
/// matching prefixes and suffixes. A repeated symbol can contribute many
/// distinct paths. No edit distance or hashed comparison is used.
fn deletions(y: &str, x: &str, n: usize, m: usize) -> usize {
    if n != m + 1 {
        return 0;
    }
    let prefix = y.chars().zip(x.chars()).take_while(|(a, b)| a == b).count();
    let suffix = y
        .chars()
        .rev()
        .zip(x.chars().rev())
        .take_while(|(a, b)| a == b)
        .count();
    (prefix + suffix + 1).saturating_sub(m)
}

fn string_noise(y: &str, x: &str, aliases: &[[String; 2]]) -> f64 {
    let n = y.chars().count();
    let m = x.chars().count();
    let background =
        -((m + 1).min(256) as f64) * LN_2 - (m as f64) * 1112064_f64.ln();
    let alias = aliases
        .iter()
        .find(|[key, _]| key == y)
        .map_or(y, |[_, value]| value.as_str());
    let reversed = y.split_whitespace().rev().collect::<Vec<_>>().join(" ");
    let mut paths =
        f64::from(u8::from(alias == x)) + f64::from(u8::from(reversed == x));
    if n == 0 {
        paths += 2. * f64::from(u8::from(x == y));
    } else {
        paths += (f64::from(u8::from(m < n && y.starts_with(x))) +
            deletions(y, x, n, m) as f64) /
            n as f64;
    }
    plus(background, paths.ln()) - 5_f64.ln()
}

/// Fold both infinite tails into endpoint bins. Differences are evaluated
/// directly on the smaller side of the mode using expm1 near unit decay.
fn measured(
    x: i64,
    mu: i64,
    origin: i64,
    width: u32,
    bins: u32,
    decay: f64,
) -> f64 {
    if bins == 1 {
        return 0.;
    }
    let lo = i128::from(x) - i128::from(mu);
    let hi = lo + i128::from(width);
    let lr = decay.ln();
    let gap = |count: i128| -(lr * count as f64).exp_m1();
    let raw = if x == origin {
        if hi <= 0 {
            (1 - hi) as f64 * lr
        } else {
            (decay + gap(hi)).ln()
        }
    } else if i128::from(x) - i128::from(origin) ==
        i128::from(bins - 1) * i128::from(width)
    {
        if lo >= 0 {
            lo as f64 * lr
        } else {
            (decay + gap(1 - lo)).ln()
        }
    } else if hi <= 0 {
        (1 - hi) as f64 * lr + gap(hi - lo).ln()
    } else if lo >= 0 {
        lo as f64 * lr + gap(hi - lo).ln()
    } else {
        (gap(hi) + decay * gap(-lo)).ln()
    };
    raw - decay.ln_1p()
}

impl Kind {
    pub(super) fn report(
        &self,
        y: &Value,
        x: &Value,
        e: f64,
    ) -> Result<f64, ChannelError> {
        let copy = if y == x { 0. } else { f64::NEG_INFINITY };
        let (signal, noise) = match (self, y, x) {
            (
                Self::Category { mass },
                Value::Category(_),
                Value::Category(i),
            ) |
            (
                Self::Relation { mass },
                Value::Relation(_),
                Value::Relation(i),
            ) => (copy, mass.get(*i).ok_or(ChannelError::Design)?.ln()),
            (Self::Text { aliases }, Value::Text(y), Value::Text(x)) => {
                (copy, string_noise(y, x, aliases))
            },
            (
                Self::Numeric {
                    origin,
                    width,
                    bins,
                    decay,
                },
                Value::Numeric(y),
                Value::Numeric(x),
            ) => (
                measured(*x, *y, *origin, *width, *bins, *decay),
                -f64::from(*bins).ln(),
            ),
            (
                Self::Time {
                    origin,
                    width,
                    bins,
                    decay,
                    offset,
                },
                Value::Time(y),
                Value::Time(x),
            ) => {
                let mu = y
                    .checked_add(i64::from(*offset))
                    .ok_or(ChannelError::Design)?;
                (
                    measured(*x, mu, *origin, *width, *bins, *decay),
                    -f64::from(*bins).ln(),
                )
            },
            (
                Self::Geographic {
                    width,
                    height,
                    decay,
                },
                Value::Geographic([a, b]),
                Value::Geographic([i, j]),
            ) => (
                measured(i64::from(*i), i64::from(*a), 0, 1, *width, *decay) +
                    measured(
                        i64::from(*j),
                        i64::from(*b),
                        0,
                        1,
                        *height,
                        *decay,
                    ),
                -f64::from(*width).ln() - f64::from(*height).ln(),
            ),
            (Self::Set { size }, Value::Set(a), Value::Set(b)) => {
                let flips = a.len() + b.len() -
                    2 * a
                        .iter()
                        .filter(|x| b.binary_search(x).is_ok())
                        .count();
                return Ok((flips as f64) * e.ln() +
                    (f64::from(*size) - flips as f64) * (-e).ln_1p());
            },
            (
                Self::Multimodal { matrix },
                Value::Multimodal(a),
                Value::Multimodal(b),
            ) => {
                let row = matrix.get(*a).ok_or(ChannelError::Design)?;
                (
                    row.get(*b).ok_or(ChannelError::Design)?.ln(),
                    -(row.len() as f64).ln(),
                )
            },
            _ => return Err(ChannelError::Design),
        };
        Ok(plus((-e).ln_1p() + signal, e.ln() + noise))
    }
}
