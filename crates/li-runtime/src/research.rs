//! One exclusive private research question. No identity assignment capability.
//! The host owns the durable journal, authorized values and independent head.
//! Retain the lease through the protected use of any returned value.

use std::collections::{BTreeMap, BTreeSet};

use li_core::dependence::{Projection, wire};
use li_core::partition::Selection;
use li_core::population::{Budget, PopulationPin};
use li_core::scoped::Ref;
use li_core::truth;
use li_inference::population::general::{
    Method, Request, Run, infer, truth as histories,
};
use li_storage::ledger::research::{Digest, Domain, Header, digest};

/// A frozen experiment. Even a change of solver seed requires a new revision.
#[derive(Clone)]
pub struct Plan {
    /// Scoped inputs and lineage.
    pub header: Header,
    /// Explicit registry selection.
    pub selection: Selection,
    /// Frozen seed, work and output limits.
    pub budget: Budget,
    /// Versioned research procedure.
    pub method: Method,
    /// Sorted pairs authorized for conditional estimation.
    pub queries: Vec<(usize, usize)>,
    /// Sorted proposal guides. Never exclusion constraints.
    pub guides: Vec<(usize, usize)>,
}

/// Confidential projection returned by the host after authorization.
pub struct Input {
    /// Independent host row order, including absent attributes.
    pub order: Vec<Ref>,
    /// Exact bytes of the typed projection. A raw matrix cannot be admitted.
    pub projection: String,
}

/// Sanitized denials. No data-dependent private details are exported.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Invalid or unsupported plan, projection or output.
    #[error("invalid private research request")]
    Invalid,
    /// Denied or interrupted use.
    #[error("research access withdrawn")]
    Denied,
    /// Host anchor mismatch or divergent operation.
    #[error("research revision conflict")]
    Conflict,
    /// Retire the local copy. Reopen under a fresh lease after reconciliation.
    #[error("private research custody uncertain")]
    Uncertain,
}

/// A host-held exclusive lease. Serialize revocation from the first check
/// through the final protected use. Re-resolve every immutable dependency
/// including support design, selection and source epochs. A change to the
/// authorization generation retires this whole scope.
pub trait Authority {
    /// Current permission covering all reads, nonreads and history.
    fn allow(&self, header: &Header) -> bool;
    /// Separately authorize the complete private history distribution
    /// and derived field summaries for exactly this revision and query.
    /// Access to a partition run alone never implies this permission.
    fn allow_anchor(
        &self,
        _receipt: &Receipt,
        _anchor: histories::Anchor,
    ) -> bool {
        false
    }
    /// Read the independent head. Absence means verified empty storage.
    fn current(&self, header: &Header) -> Result<Option<Digest>, Error>;
    /// Extract only the closed authorized projection, bounded at the source.
    fn extract(&mut self, plan: &Plan) -> Result<Input, Error>;
    /// Verify the actual ordered projection and plan against independent
    /// custody.
    fn approved(&self, plan: &Plan, input: &Digest) -> bool;
    /// Compare the head, retain the receipt, typed inputs and complete result
    /// in confidential storage and update the independent head. Fail closed
    /// until reconciliation on any indeterminate write. No publication.
    fn commit(
        &mut self,
        expected: Option<Digest>,
        receipt: &Receipt,
        plan: &Plan,
        input: &Input,
        run: &Run,
    ) -> Result<(), Error>;
}

const SETS: &str = "set_trajectory_v1";

#[derive(Clone)]
struct Snapshot {
    cut: i64,
    rows: Vec<(i64, Digest)>,
}

impl Snapshot {
    fn new(projection: &truth::Projection) -> Result<Self, Error> {
        let rows = projection
            .rows
            .iter()
            .map(|r| {
                let pin = digest(Domain::Input, &(SETS, "occurrence", r))
                    .ok_or(Error::Invalid)?;
                Ok((r.recorded_at, pin))
            })
            .collect::<Result<_, Error>>()?;
        Ok(Self {
            cut: projection.known_at,
            rows,
        })
    }
}

// One effective occurrence per key at a cut. Reusing an immutable
// reference cannot silently update the values or the recording clock.
#[derive(Default)]
struct Lineage<'a> {
    head: Option<Option<i64>>,
    seen: BTreeSet<(&'a str, &'a str)>,
    occurrences: BTreeMap<&'a str, (&'a str, Digest)>,
}

impl<'a> Lineage<'a> {
    fn admit(
        &mut self,
        h: &'a Header,
        snapshot: Option<&Snapshot>,
    ) -> Result<(), Error> {
        let previous = match (self.head, snapshot) {
            (None, _) | (Some(None), None) => None,
            (Some(Some(last)), Some(next)) if last < next.cut => Some(last),
            _ => return Err(Error::Conflict),
        };
        self.head = Some(snapshot.map(|s| s.cut));
        if let Some(s) = snapshot {
            if h.observations.len() != s.rows.len() {
                return Err(Error::Conflict);
            }
            for (id, &(recorded, pin)) in h.observations.iter().zip(&s.rows) {
                if recorded > s.cut {
                    return Err(Error::Conflict);
                }
                let fresh = self.seen.insert((id.key(), id.revision()));
                if let Some((rev, old)) =
                    self.occurrences.insert(id.key(), (id.revision(), pin)) &&
                    ((rev == id.revision() && old != pin) ||
                        (rev != id.revision() &&
                            (!fresh ||
                                previous.is_none_or(|cut| {
                                    recorded <= cut
                                }))))
                {
                    return Err(Error::Conflict);
                }
            }
        }
        Ok(())
    }
}

/// Opaque, non-publishable handle. Only a typed solve can create one.
#[derive(Clone)]
pub struct Receipt {
    header: Header,
    ordinal: usize,
    snapshot: Option<Snapshot>,
    input: Digest,
    outcome: Digest,
    seal: Digest,
}
impl Receipt {
    /// Sequence number starting at one, independent of event time.
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// Inclusive recording cut of a set-valued snapshot. Legacy
    /// transactions expose only their ordinal.
    pub fn known_at(&self) -> Option<i64> {
        self.snapshot.as_ref().map(|s| s.cut)
    }

    /// Transport-independent host commitment.
    pub fn seal(&self) -> Digest {
        self.seal
    }

    /// Input commitment for the exact typed request.
    pub fn input(&self) -> Digest {
        self.input
    }

    /// Exact result commitment. An assessment must bind this revision.
    pub fn outcome(&self) -> Digest {
        self.outcome
    }

    /// Closed authority and scientific lineage.
    pub fn header(&self) -> &Header {
        &self.header
    }

    fn expected(&self, head: Option<Digest>) -> Result<Digest, Error> {
        if let Some(s) = &self.snapshot {
            return digest(
                Domain::Revision,
                &(
                    SETS,
                    s.cut,
                    &s.rows,
                    head,
                    self.ordinal,
                    &self.header,
                    self.input,
                    self.outcome,
                ),
            )
            .ok_or(Error::Invalid);
        }
        digest(
            Domain::Revision,
            &(head, self.ordinal, &self.header, self.input, self.outcome),
        )
        .ok_or(Error::Invalid)
    }
}

/// In-memory view of host-retained receipts under one question and generation.
/// This prototype has no distributed writer, approval or v1 replay adapter.
#[derive(Default)]
pub struct Book {
    entries: Vec<Receipt>,
    retired: bool,
}

fn allowed(condition: bool) -> Result<(), Error> {
    condition.then_some(()).ok_or(Error::Denied)
}

fn same(a: &Header, b: &Header) -> bool {
    a.question == b.question && a.generation == b.generation
}

const MAX_REVISIONS: usize = 256;
const MAX_ROWS: usize = 32768;

fn input_pin(p: &Plan, input: &Input) -> Result<Digest, Error> {
    let h = &p.header;
    if input.order != h.observations ||
        input.projection.len() > wire::MAX_INPUT
    {
        return Err(Error::Invalid);
    }
    digest(
        Domain::Input,
        &(
            h,
            p.selection,
            p.method.key(),
            p.budget,
            &p.queries,
            &p.guides,
            &input.projection,
        ),
    )
    .ok_or(Error::Invalid)
}
fn output_pin(run: &Run, offset: f64) -> Result<Digest, Error> {
    digest(
        Domain::Outcome,
        &(
            &run.report,
            &run.masses,
            &run.scenarios,
            run.proposed_splits,
            run.proposed_merges,
            run.accepted_splits,
            run.accepted_merges,
            offset,
        ),
    )
    .ok_or(Error::Invalid)
}
fn set_projection(input: &Input) -> Result<truth::Projection, Error> {
    if !input.projection.trim_start().starts_with('{') {
        return Err(Error::Invalid);
    }
    let projection: truth::Projection =
        wire::decode(&input.projection).map_err(|_| Error::Invalid)?;
    if projection.rows.len() != input.order.len() {
        return Err(Error::Invalid);
    }

    Ok(projection)
}

impl Book {
    /// Reopen a nonempty private history. For a fresh question use default.
    /// The host must enforce bounds before supplying the retained handles.
    ///
    /// # Errors
    /// Refuses revoked access, missing history or divergence from the host.
    pub fn reopen(
        lease: &impl Authority,
        entries: Vec<Receipt>,
    ) -> Result<Self, Error> {
        let book = Self {
            entries,
            retired: false,
        };
        book.audit(lease)?;
        Ok(book)
    }

    fn audit(&self, lease: &impl Authority) -> Result<(), Error> {
        let first = self.entries.first().ok_or(Error::Conflict)?;
        if self.retired || self.entries.len() > MAX_REVISIONS {
            return Err(Error::Uncertain);
        }
        let mut lineage = Lineage::default();
        let mut keys = BTreeSet::new();
        let mut previous = None;
        let mut count = 0;
        let mut head = None;
        for (i, r) in self.entries.iter().enumerate() {
            let h = &r.header;
            count += h.observations.len();
            if count > MAX_ROWS ||
                !same(&first.header, h) ||
                !h.valid() ||
                !keys.insert(h.operation.key()) ||
                r.ordinal != i + 1 ||
                h.previous.as_ref() != previous ||
                r.expected(head)? != r.seal
            {
                return Err(Error::Conflict);
            }
            allowed(lease.allow(h))?;
            lineage.admit(h, r.snapshot.as_ref())?;
            previous = Some(&h.operation);
            head = Some(r.seal);
        }
        if lease.current(&first.header)? != head {
            return Err(Error::Conflict);
        }
        Ok(())
    }

    /// Latest matching authorized receipt at event time and knowledge cut.
    ///
    /// # Errors
    /// Any denied revision or unknown transaction refuses the whole read.
    pub fn as_of(
        &self,
        lease: &impl Authority,
        event: i64,
        known: usize,
    ) -> Result<Option<&Receipt>, Error> {
        self.audit(lease)?;
        let view = self.entries.get(..known).ok_or(Error::Invalid)?;
        Ok(view.iter().rev().find(|r| {
            (r.header.valid_from..r.header.valid_until).contains(&event)
        }))
    }

    /// Find a set-valued revision at a valid instant and recording cut.
    /// This clock is separate from the transaction ordinal in `as_of`.
    ///
    /// # Errors
    /// Rejects a legacy history, denied lease or missing host anchor.
    pub fn snapshot_at(
        &self,
        lease: &impl Authority,
        event: i64,
        known_at: i64,
    ) -> Result<Option<&Receipt>, Error> {
        self.audit(lease)?;
        if self.entries.iter().any(|r| r.snapshot.is_none()) {
            return Err(Error::Invalid);
        }
        Ok(self.entries.iter().rev().find(|r| {
            r.known_at().is_some_and(|c| c <= known_at) &&
                (r.header.valid_from..r.header.valid_until).contains(&event)
        }))
    }

    fn admit(
        &self,
        lease: &impl Authority,
        p: &Plan,
    ) -> Result<Option<&Receipt>, Error> {
        if self.retired {
            return Err(Error::Uncertain);
        }
        let h = &p.header;
        let n = h.observations.len();
        let valid = |pairs: &[(usize, usize)]| {
            pairs.len() <= 131072 &&
                pairs.iter().all(|&(i, j)| i < j && j < n) &&
                pairs.windows(2).all(|s| s.first() < s.last())
        };
        if !h.valid() ||
            PopulationPin::new(p.selection, n).is_err() ||
            !p.budget.valid() ||
            !valid(&p.queries) ||
            !valid(&p.guides)
        {
            return Err(Error::Invalid);
        }
        allowed(lease.allow(h))?;
        let previous = self.entries.last();
        if let Some(last) = previous {
            if !same(&last.header, h) {
                return Err(Error::Conflict);
            }
            self.audit(lease)?;
        } else if lease.current(h)?.is_some() {
            return Err(Error::Conflict);
        }
        if let Some(old) = self
            .entries
            .iter()
            .find(|r| r.header.operation.key() == h.operation.key())
        {
            if &old.header != h {
                return Err(Error::Conflict);
            }
            return Ok(Some(old));
        }
        if previous.map(|r| &r.header.operation) != h.previous.as_ref() {
            return Err(Error::Conflict);
        }
        if self.entries.len() >= MAX_REVISIONS ||
            self.entries
                .iter()
                .map(|r| r.header.observations.len())
                .sum::<usize>() +
                n >
                MAX_ROWS
        {
            return Err(Error::Invalid);
        }
        Ok(None)
    }

    /// Compile under a live fence and return only a verified result. An exact
    /// retry recomputes under the pinned method and checks the full outcome.
    ///
    /// # Errors
    /// No partial result on invalid data, interrupted inference, revoked
    /// access, independent anchor mismatch or uncertain custody.
    pub fn solve(
        &mut self,
        lease: &mut impl Authority,
        p: &Plan,
        live: impl Fn() -> bool,
    ) -> Result<Run, Error> {
        self.solve_inner(lease, p, false, live)
    }

    /// Solve a set_trajectory_v1 snapshot on a separate research lineage.
    /// The host must authorize the complete effective report set at this cut,
    /// including negative reads and the exact local vocabulary definitions.
    /// Every corrected report needs a new revision and recording time.
    /// The host retains the complete typed input and result under its lease.
    ///
    /// # Errors
    /// Rejects invalid projections, stale cuts, mixing with legacy histories,
    /// changing an immutable report, revocation and uncertain writes.
    pub fn solve_sets(
        &mut self,
        lease: &mut impl Authority,
        p: &Plan,
        live: impl Fn() -> bool,
    ) -> Result<Run, Error> {
        self.solve_inner(lease, p, true, live)
    }

    /// Recompute one separately authorized field diagnostic for a sealed
    /// set snapshot. Requires the exact historical plan, either the routed
    /// method or explicit trajectory reseating, and a replay and query budget.
    /// The field distribution is a private derivative without a receipt.
    /// Retain the host fence until the result is no longer in use.
    ///
    /// # Errors
    /// Refuses new operations, changed inputs or outcomes, missing authority,
    /// cancellation and divergence from the independently retained head.
    pub fn assess_sets(
        &self,
        lease: &mut impl Authority,
        p: &Plan,
        anchor: histories::Anchor,
        live: impl Fn() -> bool,
    ) -> Result<histories::Posterior, Error> {
        allowed(live())?;
        let receipt = self
            .admit(lease, p)?
            .filter(|r| r.snapshot.is_some())
            .ok_or(Error::Conflict)?;
        allowed(lease.allow_anchor(receipt, anchor))?;
        let input = lease.extract(p)?;
        let pin = input_pin(p, &input)?;
        if pin != receipt.input {
            return Err(Error::Conflict);
        }
        let authorized = || {
            live() &&
                lease.allow(&p.header) &&
                lease.approved(p, &pin) &&
                lease.allow_anchor(receipt, anchor)
        };
        allowed(authorized())?;
        let projection = set_projection(&input)?;
        let query = histories::Plan {
            selection: p.selection,
            budget: p.budget,
            queries: &p.queries,
            guides: &p.guides,
            anchor,
        };
        let report = if p.method == Method::TrajectoryReseat {
            histories::analyze_reseating(&projection, &query, &live)
        } else {
            histories::analyze(&projection, &query, &live)
        }
        .map_err(|_| Error::Invalid)?;
        if report.method != p.method ||
            output_pin(&report.run, report.law.total_offset())? !=
                receipt.outcome
        {
            return Err(Error::Conflict);
        }
        self.audit(lease)?;
        allowed(authorized())?;
        Ok(report.posterior)
    }

    fn solve_inner(
        &mut self,
        lease: &mut impl Authority,
        p: &Plan,
        sets: bool,
        live: impl Fn() -> bool,
    ) -> Result<Run, Error> {
        allowed(live())?;
        let retry = self.admit(lease, p)?;
        if self
            .entries
            .last()
            .is_some_and(|r| r.snapshot.is_some() != sets)
        {
            return Err(Error::Conflict);
        }
        let h = &p.header;
        let head = self.entries.last().map(Receipt::seal);
        let input = lease.extract(p)?;
        let pin = input_pin(p, &input)?;
        if retry.is_some_and(|r| r.input != pin) {
            return Err(Error::Conflict);
        }
        allowed(live() && lease.allow(h) && lease.approved(p, &pin))?;
        let (law, snapshot) = if sets {
            let projection = set_projection(&input)?;
            let law = projection
                .compile_checked(&live)
                .map_err(|_| Error::Invalid)?;
            let snapshot = Snapshot::new(&projection)?;
            if retry.is_none() {
                let mut lineage = Lineage::default();
                for r in &self.entries {
                    lineage.admit(&r.header, r.snapshot.as_ref())?;
                }
                lineage.admit(h, Some(&snapshot))?;
            }
            (law, Some(snapshot))
        } else {
            let projection: Projection =
                wire::decode(&input.projection).map_err(|_| Error::Invalid)?;
            if projection.observations.rows.len() != input.order.len() {
                return Err(Error::Invalid);
            }
            (
                projection
                    .compile_checked(&live)
                    .map_err(|_| Error::Invalid)?,
                None,
            )
        };
        let request = Request {
            method: p.method,
            selection: p.selection,
            budget: p.budget,
            queries: &p.queries,
            guides: &p.guides,
        };
        let run = infer(&law, &request, &live).map_err(|_| Error::Invalid)?;
        let outcome = output_pin(&run, law.total_offset())?;
        allowed(live() && lease.allow(h) && lease.approved(p, &pin))?;
        if lease.current(h)? != head {
            return Err(Error::Conflict);
        }
        if let Some(old) = retry {
            if old.outcome != outcome {
                return Err(Error::Conflict);
            }
            return Ok(run);
        }
        let mut entry = Receipt {
            header: h.clone(),
            ordinal: self.entries.len() + 1,
            snapshot,
            input: pin,
            outcome,
            seal: [0; 32],
        };
        entry.seal = entry.expected(head)?;
        self.retired = true;
        lease.commit(head, &entry, p, &input, &run)?;
        allowed(live() && lease.allow(h) && lease.approved(p, &pin))?;
        if lease.current(h)? != Some(entry.seal) {
            return Err(Error::Uncertain);
        }
        self.entries.push(entry);
        self.retired = false;
        Ok(run)
    }
}
