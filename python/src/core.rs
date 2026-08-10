//! Python-owned immutable adapters for LI-ESKG core and spatial values.

use bytes::Bytes;
use li_core::{
    AssociationOutcome, ContentHash, IdentityReference, Modality,
    ObservationEnvelope, ObservationId, PayloadRef, QualityMetadata, SchemaId,
    SourceId, Timestamp,
};
use li_model::{Covariance2D, GeoPoint, SpatialComponent, SpatialGaussian2D};
use li_runtime::ResolutionOutcome;
use pyo3::prelude::*;

use crate::errors::value_error;

/// Binding-owned wrapper around one modality-neutral evidence envelope.
#[derive(Debug, Clone)]
pub(crate) struct BoundObservation {
    pub(crate) envelope: ObservationEnvelope,
}

/// Validated WGS84 point.
#[pyclass(name = "GeoPoint", frozen, module = "licorne", skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PyGeoPoint {
    pub(crate) inner: GeoPoint,
}

#[pymethods]
impl PyGeoPoint {
    /// Creates a validated WGS84 point.
    #[new]
    #[pyo3(signature = (latitude, longitude, altitude_meters=None))]
    fn new(
        latitude: f64,
        longitude: f64,
        altitude_meters: Option<f64>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: GeoPoint::try_new(latitude, longitude, altitude_meters)
                .map_err(value_error)?,
        })
    }

    #[getter]
    /// Returns latitude in WGS84 degrees.
    fn latitude(&self) -> f64 {
        self.inner.latitude
    }

    #[getter]
    /// Returns longitude in WGS84 degrees.
    fn longitude(&self) -> f64 {
        self.inner.longitude
    }

    #[getter]
    /// Returns optional altitude above the reference ellipsoid in meters.
    fn altitude_meters(&self) -> Option<f64> {
        self.inner.altitude_meters
    }

    /// Returns the Haversine surface distance in meters.
    fn distance_to(&self, other: &Self) -> PyResult<f64> {
        self.inner
            .try_haversine_distance(&other.inner)
            .map_err(value_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "GeoPoint(latitude={}, longitude={}, altitude_meters={:?})",
            self.inner.latitude,
            self.inner.longitude,
            self.inner.altitude_meters
        )
    }
}

/// Validated point with isotropic uncertainty.
#[pyclass(
    name = "SpatialComponent",
    frozen,
    module = "licorne",
    skip_from_py_object
)]
#[derive(Debug, Clone, Copy)]
pub struct PySpatialComponent {
    pub(crate) inner: SpatialComponent,
}

#[pymethods]
impl PySpatialComponent {
    /// Creates a spatial component after checking its uncertainty.
    #[new]
    fn new(
        point: PyRef<'_, PyGeoPoint>,
        accuracy_meters: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: SpatialComponent::try_new(point.inner, accuracy_meters)
                .map_err(value_error)?,
        })
    }

    #[getter]
    /// Returns the validated point estimate.
    fn point(&self) -> PyGeoPoint {
        PyGeoPoint {
            inner: self.inner.position,
        }
    }

    #[getter]
    /// Returns one-sigma isotropic spatial uncertainty in meters.
    fn accuracy_meters(&self) -> f64 {
        self.inner.accuracy_meters
    }

    /// Returns Gaussian spatial compatibility in log space.
    fn log_likelihood(&self, other: &Self) -> PyResult<f64> {
        self.inner
            .try_evaluate_log_likelihood(&other.inner)
            .map_err(value_error)
    }
}

/// Validated fixed-size two-dimensional covariance matrix.
#[pyclass(
    name = "Covariance2D",
    frozen,
    module = "licorne",
    skip_from_py_object
)]
#[derive(Debug, Clone, Copy)]
pub struct PyCovariance2D {
    inner: Covariance2D,
}

#[pymethods]
impl PyCovariance2D {
    /// Creates a finite positive-semidefinite covariance matrix.
    #[new]
    fn new(xx: f64, xy: f64, yy: f64) -> PyResult<Self> {
        Ok(Self {
            inner: Covariance2D::try_new(xx, xy, yy).map_err(value_error)?,
        })
    }

    #[getter]
    /// Returns variance along the local x-axis.
    fn xx(&self) -> f64 {
        self.inner.xx()
    }

    #[getter]
    /// Returns symmetric local x/y covariance.
    fn xy(&self) -> f64 {
        self.inner.xy()
    }

    #[getter]
    /// Returns variance along the local y-axis.
    fn yy(&self) -> f64 {
        self.inner.yy()
    }
}

/// Covariance-aware Gaussian spatial summary in a local Cartesian frame.
#[pyclass(
    name = "SpatialGaussian2D",
    frozen,
    module = "licorne",
    skip_from_py_object
)]
#[derive(Debug, Clone, Copy)]
pub struct PySpatialGaussian2D {
    inner: SpatialGaussian2D,
}

#[pymethods]
impl PySpatialGaussian2D {
    /// Creates a fixed-size Gaussian from a mean in meters and covariance.
    #[new]
    fn new(
        mean_x_meters: f64,
        mean_y_meters: f64,
        covariance: PyRef<'_, PyCovariance2D>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: SpatialGaussian2D::try_new(
                [mean_x_meters, mean_y_meters],
                covariance.inner,
            )
            .map_err(value_error)?,
        })
    }

    #[getter]
    /// Returns the local Cartesian mean as `(x, y)` meters.
    fn mean_meters(&self) -> (f64, f64) {
        let [x, y] = self.inner.mean_meters();
        (x, y)
    }

    #[getter]
    /// Returns the validated covariance matrix.
    fn covariance(&self) -> PyCovariance2D {
        PyCovariance2D {
            inner: self.inner.covariance(),
        }
    }

    /// Returns covariance-aware Gaussian compatibility in log space.
    fn log_likelihood(&self, other: &Self) -> PyResult<f64> {
        self.inner
            .try_evaluate_log_likelihood(&other.inner)
            .map_err(value_error)
    }
}

/// Immutable V2 observation carrying opaque, provider-defined analysis data.
#[pyclass(
    name = "Observation",
    frozen,
    module = "licorne",
    skip_from_py_object
)]
#[derive(Debug, Clone)]
pub struct PyObservation {
    pub(crate) inner: BoundObservation,
}

#[pymethods]
impl PyObservation {
    /// Constructs validated evidence and computes BLAKE3 when no hash is
    /// given.
    #[new]
    #[pyo3(signature = (
        id,
        source,
        modality,
        event_time_micros,
        payload,
        *,
        ingestion_time_micros=None,
        content_hash=None,
        supersedes=None,
        quality_schema=0,
        quality_payload=Vec::new()
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        id: u64,
        source: u64,
        modality: u32,
        event_time_micros: i64,
        payload: Vec<u8>,
        ingestion_time_micros: Option<i64>,
        content_hash: Option<Vec<u8>>,
        supersedes: Option<u64>,
        quality_schema: u64,
        quality_payload: Vec<u8>,
    ) -> PyResult<Self> {
        let digest = match content_hash {
            Some(bytes) => {
                let exact: [u8; 32] = bytes.try_into().map_err(|_| {
                    value_error("content_hash must contain exactly 32 bytes")
                })?;
                exact
            },
            None => *blake3::hash(&payload).as_bytes(),
        };
        let quality = QualityMetadata::Opaque {
            schema: SchemaId(quality_schema),
            bytes: Bytes::from(quality_payload),
        };
        let observation_id = ObservationId(id);
        let envelope = ObservationEnvelope::new(
            observation_id,
            SourceId(source),
            Modality(modality),
            Timestamp::from_micros(event_time_micros),
            Timestamp::from_micros(
                ingestion_time_micros.unwrap_or(event_time_micros),
            ),
            PayloadRef::Inline(Bytes::from(payload)),
            quality,
            ContentHash::new(digest),
            supersedes.map(ObservationId),
        )
        .map_err(value_error)?;
        Ok(Self {
            inner: BoundObservation { envelope },
        })
    }

    #[getter]
    /// Returns the typed observation identifier.
    fn id(&self) -> u64 {
        self.inner.envelope.id().0
    }

    #[getter]
    /// Returns the evidence source identifier.
    fn source(&self) -> u64 {
        self.inner.envelope.source().0
    }

    #[getter]
    /// Returns the modality identifier.
    fn modality(&self) -> u32 {
        self.inner.envelope.modality().0
    }

    #[getter]
    /// Returns source event time in Unix epoch microseconds.
    fn event_time_micros(&self) -> i64 {
        self.inner.envelope.event_time().as_micros()
    }

    #[getter]
    /// Returns ingestion time in Unix epoch microseconds.
    fn ingestion_time_micros(&self) -> i64 {
        self.inner.envelope.ingestion_time().as_micros()
    }

    #[getter]
    /// Returns the superseded observation identifier, when correcting
    /// evidence.
    fn supersedes(&self) -> Option<u64> {
        self.inner.envelope.supersedes().map(|id| id.0)
    }

    #[getter]
    /// Returns the immutable 32-byte evidence content hash.
    fn content_hash(&self) -> Vec<u8> {
        self.inner.envelope.content_hash().as_bytes().to_vec()
    }

    #[getter]
    /// Returns inline provider-defined analysis bytes.
    fn payload(&self) -> Option<Vec<u8>> {
        match self.inner.envelope.payload() {
            PayloadRef::Inline(bytes) => Some(bytes.to_vec()),
            PayloadRef::External { .. } => None,
        }
    }

    #[getter]
    /// Returns the opaque quality-metadata schema when present.
    fn quality_schema(&self) -> Option<u64> {
        match self.inner.envelope.quality() {
            QualityMetadata::Opaque { schema, .. } => Some(schema.0),
            _ => None,
        }
    }

    #[getter]
    /// Returns opaque provider-defined quality metadata when present.
    fn quality_payload(&self) -> Option<Vec<u8>> {
        match self.inner.envelope.quality() {
            QualityMetadata::Opaque { bytes, .. } => Some(bytes.to_vec()),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Observation(id={}, source={}, modality={})",
            self.inner.envelope.id().0,
            self.inner.envelope.source().0,
            self.inner.envelope.modality().0
        )
    }
}

impl PyObservation {
    /// Wraps an already validated core envelope for provider callbacks.
    pub(crate) fn from_envelope(envelope: ObservationEnvelope) -> Self {
        Self {
            inner: BoundObservation { envelope },
        }
    }
}

/// Immutable posterior outcome returned by the asynchronous resolver.
#[pyclass(
    name = "Resolution",
    frozen,
    module = "licorne",
    skip_from_py_object
)]
#[derive(Debug, Clone)]
pub struct PyResolution {
    observation_id: u64,
    decision_id: u64,
    inference_id: u64,
    action: String,
    identity_id: Option<u64>,
    host_reference: Option<(u32, String, u64)>,
    created_identity: bool,
    probabilities: Vec<(String, f64)>,
    iterations: u32,
    residual: f64,
    exact: bool,
}

impl PyResolution {
    pub(crate) fn from_outcome(outcome: &ResolutionOutcome) -> Self {
        let (action, assigned, host_reference) = match &outcome.decision.action
        {
            li_core::DecisionAction::Assign(IdentityReference::Latent(id)) => {
                ("assign".to_owned(), Some(id.0), None)
            },
            li_core::DecisionAction::Assign(IdentityReference::Known(
                host,
            )) => (
                "assign_known".to_owned(),
                None,
                Some((
                    host.backend(),
                    host.key().to_owned(),
                    host.snapshot().get(),
                )),
            ),
            li_core::DecisionAction::CreateIdentity => (
                "create".to_owned(),
                outcome.created_identity.map(|id| id.0),
                None,
            ),
            li_core::DecisionAction::RejectNoise => {
                ("reject_noise".to_owned(), None, None)
            },
            li_core::DecisionAction::Abstain => {
                ("abstain".to_owned(), None, None)
            },
        };
        let probabilities = outcome
            .inference
            .distribution
            .entries()
            .iter()
            .map(|entry| {
                let label = match &entry.outcome {
                    AssociationOutcome::Identity(
                        IdentityReference::Latent(id),
                    ) => format!("identity:{}", id.0),
                    AssociationOutcome::Identity(
                        IdentityReference::Known(host),
                    ) => format!("known:{}:{}", host.backend(), host.key()),
                    AssociationOutcome::New => "new".to_owned(),
                    AssociationOutcome::Noise => "noise".to_owned(),
                };
                (label, entry.probability.value())
            })
            .collect();
        let diagnostics = outcome.inference.diagnostics.as_ref();
        Self {
            observation_id: outcome.observation.0,
            decision_id: outcome.decision.id.0,
            inference_id: outcome.inference.id.0,
            action,
            identity_id: assigned,
            host_reference,
            created_identity: outcome.created_identity.is_some(),
            probabilities,
            iterations: diagnostics.iterations,
            residual: diagnostics.residual,
            exact: diagnostics.stopping_reason ==
                li_core::SolverStoppingReason::Exact,
        }
    }
}

#[pymethods]
impl PyResolution {
    #[getter]
    /// Returns the observation resolved by this outcome.
    fn observation_id(&self) -> u64 {
        self.observation_id
    }

    #[getter]
    /// Returns the durable decision identifier.
    fn decision_id(&self) -> u64 {
        self.decision_id
    }

    #[getter]
    /// Returns the durable inference identifier.
    fn inference_id(&self) -> u64 {
        self.inference_id
    }

    #[getter]
    /// Returns `assign`, `create`, `reject_noise`, or `abstain`.
    fn action(&self) -> &str {
        &self.action
    }

    #[getter]
    /// Returns the assigned or newly allocated latent identity identifier.
    fn identity_id(&self) -> Option<u64> {
        self.identity_id
    }

    #[getter]
    /// Returns `(backend, key, snapshot)` for an authoritative host target.
    fn host_reference(&self) -> Option<(u32, String, u64)> {
        self.host_reference.clone()
    }

    #[getter]
    /// Reports whether this decision allocated a new identity.
    fn created_identity(&self) -> bool {
        self.created_identity
    }

    #[getter]
    /// Returns the normalized posterior as stable string labels and mass.
    fn probabilities(&self) -> Vec<(String, f64)> {
        self.probabilities.clone()
    }

    #[getter]
    /// Returns the number of Sum-Product message-passing iterations.
    fn iterations(&self) -> u32 {
        self.iterations
    }

    #[getter]
    /// Returns the final solver residual.
    fn residual(&self) -> f64 {
        self.residual
    }

    #[getter]
    /// Reports whether the posterior has exact global boundary semantics.
    fn exact(&self) -> bool {
        self.exact
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observation_rejects_invalid_content_hash() {
        let result = PyObservation::new(
            1,
            1,
            1,
            0,
            vec![1],
            None,
            Some(vec![1]),
            None,
            0,
            Vec::new(),
        );
        assert!(result.is_err());
    }

    #[test]
    fn observation_computes_hash_and_preserves_two_clocks() -> PyResult<()> {
        let observation = PyObservation::new(
            1,
            2,
            3,
            10,
            vec![1, 2, 3],
            Some(20),
            None,
            None,
            7,
            vec![9],
        )?;
        assert_eq!(observation.event_time_micros(), 10);
        assert_eq!(observation.ingestion_time_micros(), 20);
        assert_eq!(observation.content_hash().len(), 32);
        assert_eq!(observation.payload(), Some(vec![1, 2, 3]));
        assert_eq!(observation.quality_schema(), Some(7));
        assert_eq!(observation.quality_payload(), Some(vec![9]));
        Ok(())
    }

    #[test]
    fn covariance_binding_rejects_invalid_and_scores_anisotropic_data()
    -> PyResult<()> {
        assert!(PyCovariance2D::new(1.0, 2.0, 1.0).is_err());
        let covariance = PyCovariance2D::new(100.0, 0.0, 1.0)?;
        let source = SpatialGaussian2D::try_new([0.0, 0.0], covariance.inner)
            .map_err(value_error)?;
        let along_x = SpatialGaussian2D::try_new([2.0, 0.0], covariance.inner)
            .map_err(value_error)?;
        let along_y = SpatialGaussian2D::try_new([0.0, 2.0], covariance.inner)
            .map_err(value_error)?;
        assert!(
            source
                .try_evaluate_log_likelihood(&along_x)
                .map_err(value_error)? >
                source
                    .try_evaluate_log_likelihood(&along_y)
                    .map_err(value_error)?
        );
        Ok(())
    }
}
