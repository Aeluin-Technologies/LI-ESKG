//! End-to-end examples for spatial and modality-specific identity pipelines.

use std::sync::{Arc, RwLock};

use bytes::Bytes;
use li_core::{
    BayesRiskPolicy, BoundaryTreatment, CommitVersion, ContentHash,
    DecisionAction, DecisionId, HostRelation, IdentityId, IdentityReference,
    LossModel, MaterializationId, Modality, ObservationEnvelope,
    ObservationId, PayloadRef, ProviderArtifact, ProviderId, QualityMetadata,
    SchemaId, ScoreContribution, ScoreSemantics, SourceId, Timestamp,
};
use li_factors::{
    CandidateBuffer, FactorBuffer, FactorProvider, FactorTable,
    ProviderContext, ProviderError,
};
use li_inference::SumProductConfig;
use li_model::{GeoPoint, SpatialComponent};
use li_runtime::{
    HostMaterializer, MaterializationFailure, MaterializationPlanner,
    ResolutionRuntime, RuntimeSnapshot,
};
use li_storage::MemoryLedger;
use li_workspace::{HotWorkspace, WorkerScratch};
use smallvec::smallvec;

const DOCUMENT: Modality = Modality(1);
const FACE: Modality = Modality(2);
const SPATIAL: Modality = Modality(3);

#[derive(Clone, Copy)]
struct NoPlanner;

impl MaterializationPlanner for NoPlanner {
    fn plan(
        &self,
        _observation: &ObservationEnvelope,
        _decision: &DecisionAction,
    ) -> Option<HostRelation> {
        None
    }
}

#[derive(Clone, Copy)]
struct NoMaterializer;

impl HostMaterializer for NoMaterializer {
    fn materialize(
        &mut self,
        _materialization: MaterializationId,
        _relation: HostRelation,
        _decision: DecisionId,
        _commit: CommitVersion,
    ) -> Result<(), MaterializationFailure> {
        Ok(())
    }
}

fn provider_failure(provider: ProviderId, code: u32) -> ProviderError {
    ProviderError::Provider { provider, code }
}

fn observation(
    id: u64,
    modality: Modality,
    payload: &'static [u8],
) -> Result<ObservationEnvelope, li_core::EvidenceError> {
    ObservationEnvelope::new(
        ObservationId(id),
        SourceId(1),
        modality,
        Timestamp::from_micros(i64::try_from(id).unwrap_or(i64::MAX)),
        Timestamp::from_micros(i64::try_from(id).unwrap_or(i64::MAX)),
        PayloadRef::Inline(Bytes::from_static(payload)),
        QualityMetadata::Opaque {
            schema: SchemaId(100 + u64::from(modality.0)),
            bytes: Bytes::new(),
        },
        ContentHash::new([u8::try_from(id).unwrap_or(u8::MAX); 32]),
        None,
    )
}

fn runtime(
    providers: Vec<Arc<dyn FactorProvider>>,
) -> Result<
    ResolutionRuntime<MemoryLedger, NoPlanner, NoMaterializer>,
    Box<dyn std::error::Error>,
> {
    Ok(ResolutionRuntime::new(
        MemoryLedger::default(),
        NoPlanner,
        NoMaterializer,
        providers,
        RuntimeSnapshot {
            host: CommitVersion::ZERO,
            candidates: 1,
            configuration_hash: ContentHash::new([7; 32]),
        },
        SumProductConfig {
            solver_version: 1,
            max_iterations: 20,
            tolerance: 1.0e-9,
            damping: 0.0,
            candidate_log_prior: 0.0,
            new_log_prior: 0.0,
            noise_log_prior: -6.0,
            boundary_treatment: BoundaryTreatment::Global,
        },
        BayesRiskPolicy {
            policy_version: 1,
            loss_version: 1,
            loss: LossModel::new(4.0, 4.0, 4.0, 10.0)?,
        },
        HotWorkspace::with_capacity(8),
        WorkerScratch::with_capacity(8, 16, 8, 24),
        8,
    )?)
}

struct SpatialProvider {
    identity: RwLock<Option<(IdentityId, SpatialComponent)>>,
}

impl SpatialProvider {
    fn new() -> Self {
        Self {
            identity: RwLock::new(None),
        }
    }

    fn register(
        &self,
        identity: IdentityId,
        location: SpatialComponent,
    ) -> Result<(), ProviderError> {
        let mut state = self
            .identity
            .write()
            .map_err(|_| provider_failure(ProviderId(30), 1))?;
        *state = Some((identity, location));
        Ok(())
    }

    fn location(id: ObservationId) -> Result<SpatialComponent, ProviderError> {
        let (latitude, longitude) = match id.0 {
            1 => (51.5074, -0.1278),
            2 => (51.5074, -0.12779),
            _ => (40.7128, -74.0060),
        };
        let point = GeoPoint::try_new(latitude, longitude, None)
            .map_err(|_| provider_failure(ProviderId(30), 2))?;
        SpatialComponent::try_new(point, 20.0)
            .map_err(|_| provider_failure(ProviderId(30), 3))
    }
}

impl FactorProvider for SpatialProvider {
    fn artifact(&self) -> ProviderArtifact {
        ProviderArtifact {
            provider: ProviderId(30),
            schema: SchemaId(103),
            model_version: 1,
            calibration_id: 1,
        }
    }

    fn generate_candidates(
        &self,
        batch: &[ObservationEnvelope],
        _context: ProviderContext,
        output: &mut CandidateBuffer,
    ) -> Result<(), ProviderError> {
        let state = self
            .identity
            .read()
            .map_err(|_| provider_failure(ProviderId(30), 4))?;
        for (index, item) in batch.iter().enumerate() {
            let candidate = if item.modality() == SPATIAL {
                state
                    .as_ref()
                    .map(|(identity, _)| IdentityReference::Latent(*identity))
            } else {
                None
            };
            output.push_observation(index, batch.len(), candidate)?;
        }
        Ok(())
    }

    fn emit_factors(
        &self,
        batch: &[ObservationEnvelope],
        candidates: &CandidateBuffer,
        _context: ProviderContext,
        output: &mut FactorBuffer,
    ) -> Result<(), ProviderError> {
        let state = self
            .identity
            .read()
            .map_err(|_| provider_failure(ProviderId(30), 5))?;
        let Some((registered, anchor)) = state.as_ref() else {
            return Ok(());
        };
        for (index, item) in batch.iter().enumerate() {
            if item.modality() != SPATIAL {
                continue;
            }
            let domain = candidates.get(index).unwrap_or_default();
            if domain.is_empty() {
                continue;
            }
            let observed = Self::location(item.id())?;
            let score = anchor
                .try_evaluate_log_likelihood(&observed)
                .map_err(|_| provider_failure(ProviderId(30), 6))?;
            let mut potentials = Vec::with_capacity(domain.len() + 2);
            potentials.extend(domain.iter().map(|candidate| {
                if candidate == &IdentityReference::Latent(*registered) {
                    score
                } else {
                    -20.0
                }
            }));
            potentials.extend([-12.0, -16.0]);
            let contribution = ScoreContribution::new(
                score,
                ScoreSemantics::LogLikelihood,
                ProviderId(30),
                1,
                1,
                "gaussian spatial compatibility",
            )
            .map_err(|_| provider_failure(ProviderId(30), 7))?;
            output.push(FactorTable::new(
                smallvec![
                    u32::try_from(index).map_err(|_| {
                        provider_failure(ProviderId(30), 8)
                    })?
                ],
                smallvec![
                    u16::try_from(potentials.len()).map_err(|_| {
                        provider_failure(ProviderId(30), 9)
                    })?
                ],
                potentials,
                vec![contribution],
            )?);
        }
        Ok(())
    }
}

trait MockProbabilityModel: Send + Sync {
    fn probability(&self, observation: &ObservationEnvelope) -> f64;
}

struct DocumentModel;

impl MockProbabilityModel for DocumentModel {
    fn probability(&self, _observation: &ObservationEnvelope) -> f64 {
        0.97
    }
}

struct FaceModel;

impl MockProbabilityModel for FaceModel {
    fn probability(&self, _observation: &ObservationEnvelope) -> f64 {
        0.995
    }
}

struct ModalityProvider {
    artifact: ProviderArtifact,
    modality: Modality,
    identity: Arc<RwLock<Option<IdentityId>>>,
    model: Box<dyn MockProbabilityModel>,
}

impl FactorProvider for ModalityProvider {
    fn artifact(&self) -> ProviderArtifact {
        self.artifact.clone()
    }

    fn generate_candidates(
        &self,
        batch: &[ObservationEnvelope],
        _context: ProviderContext,
        output: &mut CandidateBuffer,
    ) -> Result<(), ProviderError> {
        let identity = *self
            .identity
            .read()
            .map_err(|_| provider_failure(self.artifact.provider, 10))?;
        for (index, item) in batch.iter().enumerate() {
            let candidate = (item.modality() == self.modality)
                .then_some(identity)
                .flatten()
                .map(IdentityReference::Latent);
            output.push_observation(index, batch.len(), candidate)?;
        }
        Ok(())
    }

    fn emit_factors(
        &self,
        batch: &[ObservationEnvelope],
        candidates: &CandidateBuffer,
        _context: ProviderContext,
        output: &mut FactorBuffer,
    ) -> Result<(), ProviderError> {
        for (index, item) in batch.iter().enumerate() {
            if item.modality() != self.modality {
                continue;
            }
            let domain = candidates.get(index).unwrap_or_default();
            if domain.is_empty() {
                continue;
            }
            let probability = self.model.probability(item);
            let log_odds = (probability / (1.0 - probability)).ln();
            let mut potentials = vec![log_odds; domain.len()];
            potentials.extend([-12.0, -16.0]);
            let contribution = ScoreContribution::new(
                log_odds,
                ScoreSemantics::LogLikelihoodRatio,
                self.artifact.provider,
                self.artifact.model_version,
                self.artifact.calibration_id,
                "mock calibrated model",
            )
            .map_err(|_| provider_failure(self.artifact.provider, 11))?;
            output.push(FactorTable::new(
                smallvec![u32::try_from(index).map_err(|_| {
                    provider_failure(self.artifact.provider, 12)
                })?],
                smallvec![u16::try_from(potentials.len()).map_err(|_| {
                    provider_failure(self.artifact.provider, 13)
                })?],
                potentials,
                vec![contribution],
            )?);
        }
        Ok(())
    }
}

#[test]
fn spatial_observations_resolve_to_one_identity()
-> Result<(), Box<dyn std::error::Error>> {
    let provider = Arc::new(SpatialProvider::new());
    let mut resolver = runtime(vec![provider.clone()])?;

    let first =
        resolver.process_batch(&[observation(1, SPATIAL, b"gps-a")?])?;
    let identity = first.outcomes[0].created_identity.ok_or_else(|| {
        std::io::Error::other("first location was not created")
    })?;
    provider
        .register(identity, SpatialProvider::location(ObservationId(1))?)?;

    let second =
        resolver.process_batch(&[observation(2, SPATIAL, b"gps-b")?])?;
    assert_eq!(
        second.outcomes[0].decision.action,
        DecisionAction::Assign(IdentityReference::Latent(identity))
    );
    assert_eq!(second.outcomes[0].inference.contributions.len(), 1);

    let far =
        resolver.process_batch(&[observation(3, SPATIAL, b"gps-far")?])?;
    assert_eq!(
        far.outcomes[0].decision.action,
        DecisionAction::CreateIdentity
    );
    assert_ne!(far.outcomes[0].created_identity, Some(identity));
    Ok(())
}

#[test]
fn document_and_face_pipelines_link_to_the_same_person()
-> Result<(), Box<dyn std::error::Error>> {
    let shared_identity = Arc::new(RwLock::new(None));
    let document = Arc::new(ModalityProvider {
        artifact: ProviderArtifact {
            provider: ProviderId(40),
            schema: SchemaId(101),
            model_version: 3,
            calibration_id: 2,
        },
        modality: DOCUMENT,
        identity: Arc::clone(&shared_identity),
        model: Box::new(DocumentModel),
    });
    let face = Arc::new(ModalityProvider {
        artifact: ProviderArtifact {
            provider: ProviderId(41),
            schema: SchemaId(102),
            model_version: 7,
            calibration_id: 4,
        },
        modality: FACE,
        identity: Arc::clone(&shared_identity),
        model: Box::new(FaceModel),
    });
    let mut resolver = runtime(vec![document, face])?;

    let seed = resolver.process_batch(&[observation(
        10,
        DOCUMENT,
        b"document: Ada Lovelace",
    )?])?;
    let identity = seed.outcomes[0].created_identity.ok_or_else(|| {
        std::io::Error::other("document did not create identity")
    })?;
    *shared_identity.write().map_err(|_| {
        std::io::Error::other("identity index lock poisoned")
    })? = Some(identity);

    let linked = resolver.process_batch(&[
        observation(11, DOCUMENT, b"document: A. Lovelace")?,
        observation(12, FACE, b"face-embedding: dummy")?,
    ])?;
    assert_eq!(linked.outcomes.len(), 2);
    for outcome in &linked.outcomes {
        assert_eq!(
            outcome.decision.action,
            DecisionAction::Assign(IdentityReference::Latent(identity))
        );
        assert_eq!(outcome.inference.contributions.len(), 1);
    }
    Ok(())
}
