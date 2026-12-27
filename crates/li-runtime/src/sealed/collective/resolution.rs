//! Explicit L/2.2 private resolution history. One authenticated generation
//! per file. Never fall back to a different profile or rerun a retired key.

mod influences;
use std::collections::BTreeMap;
use std::fs::File;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use li_core::scoped::{Generation, Ref};
use li_core::{CommitVersion, Probability, ProviderId};
use li_factors::FactorProvider;
use li_factors::admission::Projection;
use li_storage::ledger::acceptance::AdmissionError;
use li_storage::ledger::frame::{
    AnchorStore, Correction, FrameError, Limits as FileLimits, Outcome,
    ResolutionJournal,
};

use super::{
    Cancellation, Engine, Failure, Fence, Lane, Limits, Operation, Reply,
    SealedBatch, Status, operation_ref,
};

/// Operation requiring fresh approval over the entire history. Every check
/// covers the closed projection, including controls and discarded reads.
pub enum Access<'a> {
    /// Authenticate this complete projection before opening the file.
    Recover(&'a Projection),
    /// Schedule, derive, accept, replay, cancel or release an ordered batch.
    Batch(&'a SealedBatch),
    /// Publish this answer, rechecking all reads before sync.
    Publish(&'a SealedBatch, &'a Outcome),
    /// Access an immutable historical cut.
    History(&'a Generation, &'a Ref, CommitVersion),
    /// Query all affected cuts including formerly empty selectors.
    Affected(&'a Generation, &'a Ref),
    /// Inspect exact mentions, never a proof of independence.
    Mentions(&'a Generation, &'a Ref),
    /// Independently authorize an administrative supersession.
    Correct(&'a SealedBatch, &'a Correction),
}

/// Trusted owner of a whole-history permit. Authenticate the exact closed
/// manifest and caller, purpose, workspace and destination on every call.
/// Serialize revocation, cancellation and publication through completion,
/// including sync, anchor advancement and result transfer. Pin revocations
/// monotonically. A changed input or approval retires the entire file.
/// Never reenter the lane. Unsupported without these guarantees.
pub trait ResolutionFence: Send + Sync + 'static {
    /// Run once under fresh authority or refuse without running the action.
    fn with_history<T>(
        &self,
        access: Access<'_>,
        action: impl FnOnce() -> T,
    ) -> Option<T>;
}

/// Exclusive existing descriptor and independent authenticated anchor.
pub struct Store<A> {
    /// Owner-authorized private file, without aliases.
    pub file: File,
    /// Separate durable rollback domain.
    pub owner: A,
    /// Closed file and history budgets.
    pub limits: FileLimits,
}

struct History<A, G> {
    generation: Generation,
    journal: Mutex<ResolutionJournal<A>>,
    gate: G,
}

impl<A: AnchorStore, G: ResolutionFence> History<A, G> {
    fn transaction<T>(
        &self,
        access: Access<'_>,
        action: impl FnOnce(&mut ResolutionJournal<A>) -> Result<T, Failure>,
    ) -> Result<T, Failure> {
        self.gate
            .with_history(access, || {
                let mut journal =
                    self.journal.lock().map_err(|_| Failure::Closed)?;
                action(&mut journal)
            })
            .ok_or(Failure::Denied)?
    }
}

struct Route<A, G>(Arc<History<A, G>>);
impl<A: AnchorStore + Send + 'static, G: ResolutionFence> Fence
    for Route<A, G>
{
    fn with_access<T>(
        &self,
        b: &SealedBatch,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        self.checked_access(b, action).ok()
    }

    fn checked_access<T>(
        &self,
        b: &SealedBatch,
        action: impl FnOnce() -> T,
    ) -> Result<T, Failure> {
        self.0.transaction(Access::Batch(b), |journal| {
            if b.generation() != &self.0.generation {
                return Err(Failure::Denied);
            }
            journal.current(&operation_ref(b)?).map_err(
                |e| match failure(e) {
                    Failure::UnknownCommit => Failure::UnknownCommit,
                    _ => Failure::Denied,
                },
            )?;
            Ok(action())
        })
    }
}

struct Compute<A, G>(Arc<History<A, G>>);
impl<A: AnchorStore + Send + 'static, G: ResolutionFence> Fence
    for Compute<A, G>
{
    fn with_access<T>(
        &self,
        b: &SealedBatch,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        self.0.gate.with_history(Access::Batch(b), action)
    }
}

fn failure(error: FrameError) -> Failure {
    match error {
        FrameError::File | FrameError::Untrusted => Failure::UnknownCommit,
        FrameError::Admission(AdmissionError::Capacity) |
        FrameError::Limit => Failure::Capacity,
        FrameError::Admission(
            AdmissionError::Conflict |
            AdmissionError::Stale |
            AdmissionError::Expired,
        ) => Failure::Stale,
        FrameError::Admission(AdmissionError::Invalid) |
        FrameError::Invalid => Failure::Denied,
    }
}

/// A dedicated private lane. Drop joins the worker and closes its file.
/// The host must keep its permit and anchor available through shutdown.
pub struct ResolutionLane<A: AnchorStore + Send + 'static, G: ResolutionFence>
{
    lane: Lane<Route<A, G>>,
    history: Arc<History<A, G>>,
}

impl<A: AnchorStore + Send + 'static, G: ResolutionFence>
    ResolutionLane<A, G>
{
    /// Recover the approved file and claim a fresh writer. No callbacks
    /// into providers during recovery or terminal replay.
    pub fn open(
        projection: Projection,
        providers: BTreeMap<ProviderId, Box<dyn FactorProvider>>,
        limits: Limits,
        store: Store<A>,
        gate: G,
    ) -> Result<Self, Failure> {
        let generation = projection.generation.clone();
        let log = gate
            .with_history(Access::Recover(&projection), || {
                if providers.keys().ne(projection.providers.keys()) ||
                    limits.work == 0 ||
                    !(1..=64).contains(&limits.slots)
                {
                    return Err(Failure::Invalid);
                }
                projection.validate().map_err(|_| Failure::Invalid)?;
                ResolutionJournal::open(
                    store.file,
                    generation.clone(),
                    store.owner,
                    store.limits,
                )
                .map_err(|_| Failure::Denied)
            })
            .ok_or(Failure::Denied)??;
        let history = Arc::new(History {
            generation: generation.clone(),
            journal: Mutex::new(log),
            gate,
        });
        let engine = Engine {
            projection,
            providers,
            limits,
            gate: Arc::new(Compute(history.clone())),
        };
        let lane = Lane::start_internal(
            generation,
            limits.slots,
            Route(history.clone()),
            move |b, c| engine.resolve(b, c),
        )?;
        Ok(Self { lane, history })
    }

    /// Reserve admission. A new lane can resume an original client key.
    pub fn submit_batch(
        &self,
        batch: SealedBatch,
    ) -> Result<Operation, Failure> {
        self.history
            .gate
            .with_history(Access::Batch(&batch), || ())
            .ok_or(Failure::Denied)?;
        self.lane.submit_batch(batch)
    }

    /// Reauthorize before reporting any pending state.
    pub fn status(&self, op: &Operation) -> Result<Status, Failure> {
        self.lane.status(op)
    }

    /// If ordered before publication, leave an accepted operation unresolved.
    /// Later cancellation suppresses unread delivery without rewriting
    /// history.
    pub fn cancel(&self, op: &Operation) -> Result<(), Failure> {
        self.lane.cancel(op)
    }

    /// Consume freshly authorized ordered marginals. Timeout retains the slot.
    pub fn await_result(
        &self,
        op: &Operation,
        timeout: Duration,
    ) -> Result<Vec<Probability>, Failure> {
        self.lane.await_result(op, timeout)
    }

    /// Administratively supersede one active answer under a fresh review
    /// basis while preserving the original numerical answer and influences.
    /// This synchronous action shares a whole-history fence with release.
    /// If interrupted after acceptance, retry this exact correction.
    pub fn correct(
        &self,
        batch: &SealedBatch,
        correction: &Correction,
    ) -> Result<CommitVersion, Failure> {
        self.history
            .transaction(Access::Correct(batch, correction), |j| {
                if batch.generation() != &self.history.generation {
                    return Err(Failure::Denied);
                }
                let op = operation_ref(batch)?;
                j.accept_correction(
                    &j.head().map_err(failure)?,
                    &op,
                    batch.generation(),
                    batch.members(),
                    correction.clone(),
                )
                .map_err(failure)?;
                if let Some(revision) = j.current(&op).map_err(failure)? {
                    return Ok(revision.version);
                }
                let mut outcome = j
                    .current(&correction.predecessor)
                    .map_err(failure)?
                    .ok_or(Failure::Stale)?
                    .outcome
                    .clone();
                outcome.correction = Some(correction.clone());
                let receipt = j
                    .resolve(&j.head().map_err(failure)?, &op, outcome)
                    .map_err(failure)?;
                Ok(receipt.version)
            })
    }

    /// Read the authorized historical answer at an exact recording cut.
    pub fn as_of(
        &self,
        op: &Ref,
        cut: CommitVersion,
    ) -> Result<Option<Outcome>, Failure> {
        self.history.transaction(
            Access::History(&self.history.generation, op, cut),
            |j| {
                Ok(j.as_of(op, cut)
                    .map_err(failure)?
                    .map(|r| r.outcome.clone()))
            },
        )
    }

    /// Conservative invalidation always covers the entire history.
    pub fn affected(&self, r: &Ref) -> Result<Vec<CommitVersion>, Failure> {
        self.history
            .transaction(Access::Affected(&self.history.generation, r), |j| {
                Ok(j.affected(r).map_err(failure)?.to_vec())
            })
    }

    /// Recording cuts explicitly mentioning a reference. Private audit only.
    pub fn direct_mentions(
        &self,
        r: &Ref,
    ) -> Result<Vec<CommitVersion>, Failure> {
        self.history
            .transaction(Access::Mentions(&self.history.generation, r), |j| {
                Ok(j.direct_mentions(r).map_err(failure)?.to_vec())
            })
    }
}

impl<A: AnchorStore + Send + 'static, G: ResolutionFence>
    Engine<Compute<A, G>>
{
    fn resolve(
        &self,
        b: &SealedBatch,
        c: &Cancellation,
    ) -> Result<Reply, Failure> {
        let history = &self.gate.0;
        let op = self.operation(b)?;
        let cached = history.transaction(Access::Batch(b), |j| {
            let Some(revision) = j.current(&op).map_err(failure)? else {
                return Ok(None);
            };
            let outcome = &revision.outcome;
            if outcome.correction.is_some() ||
                outcome.members.iter().map(|(r, _)| r).ne(b.members())
            {
                return Err(Failure::Stale);
            }
            Ok(Some(Reply {
                generation: b.generation().clone(),
                operation: b.operation(),
                members: outcome.members.to_vec(),
            }))
        })?;
        if let Some(reply) = cached {
            return Ok(reply);
        }
        self.preflight(b, c)?;
        history.transaction(Access::Batch(b), |j| {
            if c.requested() {
                return Err(Failure::Cancelled);
            }
            j.accept(
                &j.head().map_err(failure)?,
                &op,
                b.generation(),
                b.members(),
            )
            .map_err(failure)?;
            Ok(())
        })?;
        let (reply, model) = self.infer(b, c)?;
        let outcome = Outcome {
            members: reply.members.clone().into_boxed_slice(),
            influences: influences::ordered(&model)?,
            correction: None,
        };
        history.transaction(Access::Publish(b, &outcome), |j| {
            if c.requested() {
                return Err(Failure::Cancelled);
            }
            j.resolve(&j.head().map_err(failure)?, &op, outcome.clone())
                .map_err(failure)?;
            Ok(())
        })?;
        Ok(reply)
    }
}
