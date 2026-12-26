//! Built-in profiles over host-approved, row-aligned observations.

use super::{CandidateProvider, Pair, Proposals};
use crate::admission::AdmissionError;

/// Semantic family. Several strategies may select from the same modality.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Modality {
    /// Probabilistic structured record linkage.
    Structured,
    /// Position or neighborhood.
    Spatial,
    /// Observation time.
    Temporal,
    /// Comparable visual descriptors.
    Visual,
    /// Document mentions or references.
    Document,
    /// Relation, role, event or history references.
    Contextual,
}

/// Only describes evidence available for *separate* factor admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Contribution {
    /// No probabilistic contribution.
    RetrievalOnly,
    /// Companion conditional pair scores, dependent through shared inputs.
    ConditionalPair,
}

/// Provider contract. The generation pins exact parameters, conditioning,
/// population, dependencies, approved extraction and operational limits.
#[derive(Clone, Copy)]
pub struct Profile {
    /// Observation family.
    pub modality: Modality,
    /// Version of this retrieval algorithm.
    pub version: u64,
    /// Selection requirements.
    pub admission: &'static str,
    /// Interpretation of accompanying evidence.
    pub contribution: Contribution,
    /// Scientific restriction on use.
    pub limitation: &'static str,
}

/// One selection strategy. Zero-based row positions must follow the sealed
/// order. Missing values cannot admit a pair. Reference lists use increasing
/// positive IDs from a shared, authenticated namespace.
#[derive(Clone, Copy)]
pub enum Signal<'a> {
    /// All unique unthresholded pairs from the admitted Splink result.
    Structured(&'a [Pair]),
    /// Spherical great-circle proximity.
    Spatial {
        /// WGS84 latitude and longitude in degrees.
        points: &'a [Option<(f64, f64)>],
        /// Inclusive radius in metres.
        metres: f64,
    },
    /// Shared approved cells, e.g. host-expanded H3 neighborhoods.
    SpatialCells(&'a [Vec<u64>]),
    /// Symmetric time window after clock alignment.
    Temporal {
        /// UTC microseconds from one epoch.
        micros: &'a [Option<i64>],
        /// Inclusive maximum separation in microseconds.
        tolerance: u64,
    },
    /// Angular proximity within one approved encoder and preprocessing pin.
    Visual {
        /// Nonzero finite descriptors of one common dimension.
        vectors: &'a [Option<Vec<f32>>],
        /// Inclusive minimum cosine similarity in [-1, 1].
        cosine: f64,
    },
    /// Shared reference in an authorized document projection.
    Document(&'a [Vec<u64>]),
    /// Shared relation, role, history or event reference.
    Contextual(&'a [Vec<u64>]),
    /// Independent, host-confined implementation.
    External(&'a dyn CandidateProvider),
}

impl CandidateProvider for Signal<'_> {
    fn profile(&self) -> Profile {
        use Modality::*;
        let (modality, admission, limitation) = match self {
            Self::Structured(_) => (
                Structured,
                "complete authorized Splink support",
                "scores share observations and frequency statistics",
            ),
            Self::Spatial { .. } => (
                Spatial,
                "within spherical radius",
                "ignores geodetic error and altitude",
            ),
            Self::SpatialCells(_) => (
                Spatial,
                "shared approved cell",
                "cell boundaries can omit nearby pairs",
            ),
            Self::Temporal { .. } => (
                Temporal,
                "within aligned time window",
                "coincidence is not persistence",
            ),
            Self::Visual { .. } => (
                Visual,
                "cosine above or at threshold",
                "similarity depends on encoder and drift",
            ),
            Self::Document(_) => (
                Document,
                "shared mention reference",
                "mentions can have multiple referents",
            ),
            Self::Contextual(_) => (
                Contextual,
                "shared context reference",
                "participants can share roles",
            ),
            Self::External(provider) => return provider.profile(),
        };
        Profile {
            modality,
            version: 1,
            admission,
            limitation,
            contribution: if modality == Structured {
                Contribution::ConditionalPair
            } else {
                Contribution::RetrievalOnly
            },
        }
    }

    fn generate(
        &self,
        sink: &mut Proposals<'_>,
    ) -> Result<(), AdmissionError> {
        match *self {
            Self::Structured(pairs) => {
                pairs.iter().try_for_each(|&(a, b)| sink.offer(a, b))
            },
            Self::Spatial { points, metres } => spatial(points, metres, sink),
            Self::Temporal { micros, tolerance } => {
                scan(micros, sink, |a, b, _| {
                    Ok(a.zip(*b)
                        .is_some_and(|(x, y)| x.abs_diff(y) <= tolerance))
                })
            },
            Self::Visual { vectors, cosine } => visual(vectors, cosine, sink),
            Self::SpatialCells(rows) |
            Self::Document(rows) |
            Self::Contextual(rows) => references(rows, sink),
            Self::External(provider) => provider.generate(sink),
        }
    }
}

fn aligned(
    rows: usize,
    sink: &mut Proposals<'_>,
) -> Result<(), AdmissionError> {
    if rows != sink.len() {
        return Err(AdmissionError::Projection);
    }
    sink.charge(rows)
}

fn scan<T>(
    rows: &[T],
    sink: &mut Proposals<'_>,
    matches: impl Fn(&T, &T, &mut Proposals<'_>) -> Result<bool, AdmissionError>,
) -> Result<(), AdmissionError> {
    aligned(rows.len(), sink)?;
    for (i, a) in rows.iter().enumerate() {
        for (j, b) in rows.iter().enumerate().take(i) {
            sink.charge(1)?;
            if matches(a, b, sink)? {
                sink.offer(j, i)?;
            }
        }
    }
    Ok(())
}

fn spatial(
    points: &[Option<(f64, f64)>],
    metres: f64,
    sink: &mut Proposals<'_>,
) -> Result<(), AdmissionError> {
    aligned(points.len(), sink)?;
    if !metres.is_finite() ||
        metres < 0. ||
        points.iter().flatten().any(|(lat, lon)| {
            !(-90.0..=90.0).contains(lat) || !(-180.0..=180.0).contains(lon)
        })
    {
        return Err(AdmissionError::Projection);
    }
    scan(points, sink, |a, b, _| {
        let Some(((lat, lon), (other_lat, other_lon))) = a.zip(*b) else {
            return Ok(false);
        };
        let dlat = (lat - other_lat).to_radians();
        let delta = (lon - other_lon).abs();
        let dlon = delta.min(360. - delta).to_radians();
        let hav = (dlat / 2.).sin().powi(2) +
            lat.to_radians().cos() *
                other_lat.to_radians().cos() *
                (dlon / 2.).sin().powi(2);
        let distance = 2. * 6_371_008.8 * hav.clamp(0., 1.).sqrt().asin();
        Ok(distance <= metres)
    })
}

fn visual(
    vectors: &[Option<Vec<f32>>],
    cosine: f64,
    sink: &mut Proposals<'_>,
) -> Result<(), AdmissionError> {
    aligned(vectors.len(), sink)?;
    if !(-1.0..=1.0).contains(&cosine) {
        return Err(AdmissionError::Projection);
    }
    let mut dimension = None;
    for vector in vectors.iter().flatten() {
        if !(1..=4096).contains(&vector.len()) ||
            *dimension.get_or_insert(vector.len()) != vector.len()
        {
            return Err(AdmissionError::Projection);
        }
        sink.charge(vector.len())?;
        if vector.iter().any(|x| !x.is_finite()) ||
            vector.iter().all(|&x| x == 0.)
        {
            return Err(AdmissionError::Projection);
        }
    }
    scan(vectors, sink, |a, b, sink| {
        let (Some(a), Some(b)) = (a, b) else {
            return Ok(false);
        };
        sink.charge(a.len())?;
        let (mut aa, mut bb, mut dot) = (0., 0., 0.);
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (f64::from(x), f64::from(y));
            aa += x * x;
            bb += y * y;
            dot += x * y;
        }
        Ok(dot / (aa * bb).sqrt() >= cosine)
    })
}

fn references(
    rows: &[Vec<u64>],
    sink: &mut Proposals<'_>,
) -> Result<(), AdmissionError> {
    aligned(rows.len(), sink)?;
    for row in rows {
        if row.len() > 512 {
            return Err(AdmissionError::Budget);
        }
        sink.charge(row.len())?;
        if row.first() == Some(&0) || !row.is_sorted_by(|a, b| a < b) {
            return Err(AdmissionError::Projection);
        }
    }
    scan(rows, sink, |a, b, sink| {
        sink.charge(a.len() + b.len())?;
        let mut other = b.iter().copied().peekable();
        for &key in a {
            while other.next_if(|&candidate| candidate < key).is_some() {}
            if other.peek() == Some(&key) {
                return Ok(true);
            }
        }
        Ok(false)
    })
}
