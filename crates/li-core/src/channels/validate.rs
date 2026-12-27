//! Admission before allocating the log matrix or evaluating any score.
use std::collections::BTreeSet;

use super::types::{Kind, Mask};
use super::{ChannelError, Observations, Scenario, Trajectory, Value, ensure};

fn interior(x: f64) -> bool {
    (1e-12..=1. - 1e-12).contains(&x)
}

fn distribution(mass: &[f64]) -> bool {
    (1..=4096).contains(&mass.len()) &&
        mass.iter().all(|&x| (1e-12..=1.).contains(&x)) &&
        (mass.iter().sum::<f64>() - 1.).abs() <= 1e-12
}

fn text(x: &str) -> bool {
    x.len() <= 1024 && x.chars().count() <= 256
}

impl Kind {
    fn valid(&self) -> bool {
        match self {
            Self::Text { aliases } => {
                let mut keys = BTreeSet::new();
                aliases.len() <= 256 &&
                    aliases
                        .iter()
                        .all(|[x, y]| text(x) && text(y) && keys.insert(x))
            },
            Self::Category { mass } | Self::Relation { mass } => {
                distribution(mass)
            },
            Self::Numeric {
                origin,
                width,
                bins,
                decay,
            } |
            Self::Time {
                origin,
                width,
                bins,
                decay,
                ..
            } => {
                (1..=1_000_000_000).contains(bins) &&
                    *width > 0 &&
                    interior(*decay) &&
                    origin
                        .checked_add(i64::from(*bins) * i64::from(*width))
                        .is_some()
            },
            Self::Geographic {
                width,
                height,
                decay,
            } => {
                (1..=65536).contains(width) &&
                    (1..=65536).contains(height) &&
                    interior(*decay)
            },
            Self::Set { size } => (1..=64).contains(size),
            Self::Multimodal { matrix } => {
                (1..=128).contains(&matrix.len()) &&
                    matrix.first().is_some_and(|first| {
                        first.len() <= 128 &&
                            matrix.iter().all(|row| {
                                row.len() == first.len() && distribution(row)
                            })
                    })
            },
        }
    }

    fn accepts(&self, value: &Value, report: bool) -> bool {
        match (self, value) {
            (Self::Category { mass }, Value::Category(x)) |
            (Self::Relation { mass }, Value::Relation(x)) => *x < mass.len(),
            (Self::Text { .. }, Value::Text(x)) => text(x),
            (
                Self::Numeric {
                    origin,
                    width,
                    bins,
                    ..
                },
                Value::Numeric(x),
            ) |
            (
                Self::Time {
                    origin,
                    width,
                    bins,
                    ..
                },
                Value::Time(x),
            ) => {
                let offset = if let Self::Time { offset, .. } = self {
                    i64::from(*offset)
                } else {
                    0
                };
                if !report {
                    return x.checked_add(offset).is_some();
                }
                let delta = i128::from(*x) - i128::from(*origin);
                delta >= 0 &&
                    delta % i128::from(*width) == 0 &&
                    delta / i128::from(*width) < i128::from(*bins)
            },
            (
                Self::Geographic { width, height, .. },
                Value::Geographic([x, y]),
            ) => x < width && y < height,
            (Self::Set { size }, Value::Set(xs)) => {
                xs.len() <= *size as usize &&
                    xs.is_sorted_by(|a, b| a < b) &&
                    xs.last().is_none_or(|x| x < size)
            },
            (Self::Multimodal { matrix }, Value::Multimodal(x)) => {
                if report {
                    matrix.first().is_some_and(|row| *x < row.len())
                } else {
                    *x < matrix.len()
                }
            },
            _ => false,
        }
    }
}

impl Observations {
    pub(super) fn validate(
        &self,
        states: &[Trajectory],
        params: &Scenario,
        live: &mut impl FnMut() -> bool,
    ) -> Result<(), ChannelError> {
        let fields = self.schema.len();
        ensure(
            (1..=16).contains(&fields) &&
                (1..=4096).contains(&self.rows.len()) &&
                (1..=64).contains(&states.len()) &&
                (1..=16).contains(&params.sources.len()) &&
                (1..=4096).contains(&params.documents.len()),
        )?;
        ensure(params.documents.iter().all(|x| (0.0..=1.).contains(x)))?;
        for source in &params.sources {
            ensure(
                (0.0..=1.).contains(&source.bad) &&
                    (0.0..=1.).contains(&source.stale) &&
                    source.error.len() == fields &&
                    source.absence.len() == fields &&
                    source
                        .error
                        .iter()
                        .chain(&source.absence)
                        .all(|p| interior(*p)),
            )?;
        }
        for (index, field) in self.schema.iter().enumerate() {
            ensure(field.kind.valid())?;
            ensure(match &field.mask {
                Mask::Mcar { absent } => interior(*absent),
                Mask::Mar {
                    driver,
                    equals,
                    absent,
                } => {
                    interior(*absent) &&
                        *driver < index &&
                        self.schema
                            .get(*driver)
                            .is_some_and(|f| f.kind.accepts(equals, true))
                },
                Mask::Mnar { equals, absent } => {
                    interior(*absent) && field.kind.accepts(equals, false)
                },
            })?;
        }
        let start = self
            .rows
            .iter()
            .map(|r| r.time)
            .min()
            .ok_or(ChannelError::Design)?;
        for state in states {
            if !live() {
                return Err(ChannelError::Cancelled);
            }
            ensure(
                (1..=32).contains(&state.versions.len()) &&
                    state
                        .versions
                        .first()
                        .is_some_and(|v| v.since <= start) &&
                    state.versions.is_sorted_by(|a, b| a.since < b.since),
            )?;
            for version in &state.versions {
                ensure(
                    version.fields.len() == fields &&
                        version
                            .fields
                            .iter()
                            .zip(&self.schema)
                            .all(|(y, f)| f.kind.accepts(y, false)),
                )?;
            }
        }
        for row in &self.rows {
            if !live() {
                return Err(ChannelError::Cancelled);
            }
            ensure(
                row.source < params.sources.len() &&
                    row.document < params.documents.len() &&
                    row.fields.len() == fields &&
                    row.fields.iter().zip(&self.schema).all(|(x, f)| {
                        x.as_ref().is_none_or(|v| f.kind.accepts(v, true))
                    }),
            )?;
        }
        Ok(())
    }
}
