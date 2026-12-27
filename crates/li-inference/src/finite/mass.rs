//! Shared compensated accumulation for probabilities of disjoint events.

use super::SolveError;

#[derive(Default)]
pub(crate) struct Mass {
    total: f64,
    correction: f64,
}

impl Mass {
    pub(crate) fn add(&mut self, value: f64) {
        let adjusted = value - self.correction;
        let next = self.total + adjusted;
        self.correction = (next - self.total) - adjusted;
        self.total = next;
    }

    pub(crate) fn total(&self) -> f64 {
        self.total
    }

    pub(crate) fn probability(&self) -> Result<f64, SolveError> {
        // The dense enumerator admits laws within 1e-10 of unit mass.
        // Repair only excess roundoff on an already normalized support.
        if !(0.0..=1.0 + 1e-10).contains(&self.total) {
            return Err(SolveError::Numeric);
        }
        Ok(self.total.min(1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_roundoff_at_the_upper_boundary_is_repaired() {
        for value in [-1e-14, 1.0 + 1e-9, f64::NAN, f64::INFINITY] {
            let mut mass = Mass::default();
            mass.add(value);
            assert_eq!(mass.probability(), Err(SolveError::Numeric));
        }
        let mut mass = Mass::default();
        mass.add(1.0 + f64::EPSILON);
        assert_eq!(mass.probability(), Ok(1.0));
    }
}
