//! Explicit evidence semantics for the preauthorized research route.
//! No variant selects a partition prior, inference method or decision.
use serde::{Deserialize, Serialize};

/// Scientific interpretation of one evidence revision.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum EvidenceLaw {
    /// Normalized categorical channel conditional on sources and masks.
    #[serde(rename = "categorical-redraw/v1")]
    CategoricalRedrawV1,
    /// Uncorrected composite energy on pairs.
    #[serde(rename = "full-population/v1")]
    PairCompositeV1,
    /// Log factors scaled by a separately pinned inverse temperature.
    #[serde(rename = "tempered-composite/v1")]
    TemperedV1,
    /// Per-endpoint attraction cap with linear sharing.
    #[serde(rename = "endpoint-budget/v1")]
    LinearBudgetV1,
    /// Per-endpoint attraction cap with excess odds sharing.
    #[serde(rename = "endpoint-budget/v2")]
    OddsBudgetV2,
}

/// A finite observed alphabet, conditional on an ignorable mask.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Channel {
    /// Cardinality including categories absent from these records.
    pub levels: usize,
    /// Redraw probabilities per source in parts per million.
    pub redraw_ppm: Vec<u32>,
    /// Encoded observations in population order. None contributes unit mass.
    pub values: Vec<Option<usize>>,
}

/// The copy/redraw channel for a single observed occurrence.
#[derive(Clone, Copy, Debug)]
pub struct Emission {
    /// Category in the fixed field alphabet.
    pub category: usize,
    /// Conditional probability of redrawing, including accidental agreement.
    pub noise: f64,
    /// Log likelihood ratio of matching vs other latent categories.
    pub contrast: f64,
}

/// Checked, source-conditioned input for categorical redraw v1.
#[derive(Clone, Debug)]
pub struct Observations {
    fields: Vec<(usize, Vec<Option<Emission>>)>,
    n: usize,
}

impl Observations {
    /// Freeze a bounded roster with one source identifier per occurrence.
    ///
    /// # Errors
    /// Reject mismatched rosters, unsupported alphabets, deterministic
    /// channels or unknown sources, including in an entirely missing field.
    pub fn new(
        sources: Vec<usize>,
        fields: Vec<Channel>,
    ) -> Result<Self, &'static str> {
        let n = sources.len();
        if !(2..=512).contains(&n) || !(1..=4).contains(&fields.len()) {
            return Err("unsupported shape");
        }
        let count = fields.first().ok_or("no fields")?.redraw_ppm.len();
        let mut columns = Vec::with_capacity(fields.len());
        for c in fields {
            if !(2..=4096).contains(&c.levels)
                || !(1..=64).contains(&count)
                || c.redraw_ppm.len() != count
                || c.values.len() != n
                || c.redraw_ppm.iter().any(|e| !(1_000..=999_000).contains(e))
            {
                return Err("unsupported channel");
            }
            let mut rows = Vec::with_capacity(n);
            for (value, &s) in c.values.into_iter().zip(&sources) {
                let noise =
                    f64::from(*c.redraw_ppm.get(s).ok_or("unknown source")?)
                        / 1e6;
                if value.is_some_and(|x| x >= c.levels) {
                    return Err("category outside alphabet");
                }
                rows.push(value.map(|category| Emission {
                    category,
                    noise,
                    contrast: ((1. - noise) * c.levels as f64 / noise).ln_1p(),
                }));
            }
            columns.push((c.levels, rows));
        }
        Ok(Self { fields: columns, n })
    }

    /// The evidence type is determined by construction.
    pub fn law(&self) -> EvidenceLaw {
        EvidenceLaw::CategoricalRedrawV1
    }

    /// Authorized population length.
    pub fn size(&self) -> usize {
        self.n
    }

    /// Alphabet sizes and encoded columns in declaration order.
    pub fn fields(
        &self,
    ) -> impl ExactSizeIterator<Item = (usize, &[Option<Emission>])> {
        self.fields.iter().map(|(k, f)| (*k, f.as_slice()))
    }

    /// Direct latent summation for a complete proposed partition.
    /// Includes the absolute observation normalization. No prior term.
    ///
    /// # Errors
    /// Reject a missing, extra or noncanonical allocation.
    pub fn log_likelihood(
        &self,
        world: &[usize],
    ) -> Result<f64, &'static str> {
        if world.len() != self.n {
            return Err("different population");
        }
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (i, &z) in world.iter().enumerate() {
            if z == groups.len() {
                groups.push(Vec::new());
            }
            groups.get_mut(z).ok_or("noncanonical world")?.push(i);
        }
        let mut sum = 0.;
        for (k, field) in self.fields() {
            let width = k as f64;
            let mut weights = vec![0.0_f64; k];
            for group in &groups {
                weights.fill(0.);
                for &i in group {
                    if let Some(e) = field.get(i).ok_or("row")? {
                        let baseline = (e.noise / width).ln();
                        for (y, l) in weights.iter_mut().enumerate() {
                            *l += if y == e.category {
                                (1. - e.noise + e.noise / width).ln()
                            } else {
                                baseline
                            };
                        }
                    }
                }
                let top =
                    weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                sum += top
                    + (weights.iter().map(|v| (v - top).exp()).sum::<f64>()
                        / width)
                        .ln();
            }
        }
        Ok(sum)
    }
}
