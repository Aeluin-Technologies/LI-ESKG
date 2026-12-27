//! Typed conditional measurement laws for private v2 research.
//!
//! Authorize and bound the whole projection before deserialization. The
//! compiler receives no permissions, does no fitting, and only returns
//! absolute log probabilities conditional on one shared scenario.

mod emission;
mod types;
mod validate;

use types::{Mask, Source, Version};
pub use types::{Observations, Row, Scenario, Trajectory, Value};

/// Privacy-safe refusals from the typed channel compiler.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ChannelError {
    /// Incompatible schema, roster, support or bounds.
    #[error("unsupported measurement design")]
    Design,
    /// A finite log probability was outside the supported range.
    #[error("unsupported measurement probability")]
    Numerical,
    /// The caller stopped the operation. No partial matrix is returned.
    #[error("measurement compilation cancelled")]
    Cancelled,
}

fn ensure(ok: bool) -> Result<(), ChannelError> {
    if ok {
        Ok(())
    } else {
        Err(ChannelError::Design)
    }
}

fn plus(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

impl Mask {
    fn missing(&self, row: &Row, y: &Value, base: f64) -> f64 {
        match self {
            Self::Mcar { absent } => *absent,
            Self::Mar {
                driver,
                equals,
                absent,
            } if row.fields.get(*driver).and_then(Option::as_ref) ==
                Some(equals) =>
            {
                *absent
            },
            Self::Mnar { equals, absent } if equals == y => *absent,
            _ => base,
        }
    }
}

impl Observations {
    /// Compile one scenario. Use compile_checked for interruptible work.
    ///
    /// # Errors
    /// Reject mismatched projections and invalid probability laws.
    pub fn compile(
        &self,
        states: &[Trajectory],
        scenario: &Scenario,
    ) -> Result<Vec<Vec<f64>>, ChannelError> {
        self.compile_checked(states, scenario, || true)
    }

    /// Return one row of log masses per event, in trajectory order.
    /// The maximum matrix size is 4096 × 64 doubles. Every cell visits
    /// up to four regimes and 16 fields, each with a bounded alphabet,
    /// string length, rewrite table and set size. Liveness is checked in
    /// validation, before each event and once per eight trajectories.
    ///
    /// # Errors
    /// Refuse unsupported designs, cancellation and numerical failure.
    pub fn compile_checked(
        &self,
        states: &[Trajectory],
        scenario: &Scenario,
        mut live: impl FnMut() -> bool,
    ) -> Result<Vec<Vec<f64>>, ChannelError> {
        self.validate(states, scenario, &mut live)?;
        let mut matrix = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            let source = scenario
                .sources
                .get(row.source)
                .ok_or(ChannelError::Design)?;
            let doc = *scenario
                .documents
                .get(row.document)
                .ok_or(ChannelError::Design)?;
            let mut values = Vec::with_capacity(states.len());
            for (index, state) in states.iter().enumerate() {
                if index % 8 == 0 && !live() {
                    return Err(ChannelError::Cancelled);
                }
                let mass = self.event(row, state, source, doc)?;
                if !(-1e9..=0.).contains(&mass) {
                    return Err(ChannelError::Numerical);
                }
                values.push(mass);
            }
            matrix.push(values);
        }
        if !live() {
            return Err(ChannelError::Cancelled);
        }
        Ok(matrix)
    }

    fn event(
        &self,
        row: &Row,
        state: &Trajectory,
        source: &Source,
        doc: f64,
    ) -> Result<f64, ChannelError> {
        let index = state
            .versions
            .partition_point(|v| v.since <= row.time)
            .checked_sub(1)
            .ok_or(ChannelError::Design)?;
        let current = state.versions.get(index).ok_or(ChannelError::Design)?;
        let previous = state
            .versions
            .get(index.saturating_sub(1))
            .ok_or(ChannelError::Design)?;
        let good = (-source.bad).ln_1p() + (-doc).ln_1p();
        let bad = plus(source.bad.ln(), (-source.bad).ln_1p() + doc.ln());
        let mut total = f64::NEG_INFINITY;
        for (poor, quality) in [(false, good), (true, bad)] {
            if quality == f64::NEG_INFINITY {
                continue;
            }
            for (read, weight) in [
                (current, (-source.stale).ln_1p()),
                (previous, source.stale.ln()),
            ] {
                if weight == f64::NEG_INFINITY {
                    continue;
                }
                let term = self.joint(row, source, current, read, poor)?;
                total = plus(total, quality + weight + term);
            }
        }
        Ok(total)
    }

    fn joint(
        &self,
        row: &Row,
        source: &Source,
        current: &Version,
        read: &Version,
        poor: bool,
    ) -> Result<f64, ChannelError> {
        let mut score = 0.;
        for (j, field) in self.schema.iter().enumerate() {
            let truth = current.fields.get(j).ok_or(ChannelError::Design)?;
            let base = *source.absence.get(j).ok_or(ChannelError::Design)?;
            let absent = field.mask.missing(row, truth, base);
            if let Some(value) =
                row.fields.get(j).ok_or(ChannelError::Design)?
            {
                let noise =
                    *source.error.get(j).ok_or(ChannelError::Design)?;
                let error = if poor { (1. + noise) / 2. } else { noise };
                let y = read.fields.get(j).ok_or(ChannelError::Design)?;
                score +=
                    (-absent).ln_1p() + field.kind.report(y, value, error)?;
            } else {
                score += absent.ln();
            }
        }
        Ok(score)
    }
}
