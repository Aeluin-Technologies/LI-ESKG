//! Typed optional signals in the exact ordered roster of a private lease.

use li_core::scoped::{Generation, Ref};
use li_core::{ProviderArtifact, ProviderId};
use li_factors::admission::AdmissionError;
use li_factors::candidates::{Channel, Signal};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) enum View {
    Spatial(Vec<Option<(f64, f64)>>, f64),
    SpatialCells(Vec<Vec<u64>>),
    Temporal(Vec<Option<i64>>, u64),
    Visual(Vec<Option<Vec<f32>>>, f64),
    Document(Vec<Vec<u64>>),
    Contextual(Vec<Vec<u64>>),
}

impl View {
    fn signal(&self) -> (&'static str, Signal<'_>) {
        match self {
            Self::Spatial(points, metres) => (
                "Spatial",
                Signal::Spatial {
                    points,
                    metres: *metres,
                },
            ),
            Self::SpatialCells(values) => {
                ("SpatialCells", Signal::SpatialCells(values))
            },
            Self::Temporal(micros, tolerance) => (
                "Temporal",
                Signal::Temporal {
                    micros,
                    tolerance: *tolerance,
                },
            ),
            Self::Visual(vectors, cosine) => (
                "Visual",
                Signal::Visual {
                    vectors,
                    cosine: *cosine,
                },
            ),
            Self::Document(values) => ("Document", Signal::Document(values)),
            Self::Contextual(values) => {
                ("Contextual", Signal::Contextual(values))
            },
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Strategy {
    kind: String,
    provider: u64,
    schema: u64,
    model_version: u64,
    calibration_id: u64,
}

impl Strategy {
    pub fn artifact(&self) -> ProviderArtifact {
        ProviderArtifact {
            provider: ProviderId(self.provider),
            schema: li_core::SchemaId(self.schema),
            model_version: self.model_version,
            calibration_id: self.calibration_id,
        }
    }

    pub fn channel<'a>(
        &self,
        generation: &'a Generation,
        observations: &'a [Ref],
        view: &'a View,
    ) -> Result<Channel<'a>, AdmissionError> {
        let (kind, signal) = view.signal();
        if self.kind != kind {
            return Err(AdmissionError::Projection);
        }
        Ok(Channel {
            generation,
            observations,
            artifact: self.artifact(),
            signal,
        })
    }
}
