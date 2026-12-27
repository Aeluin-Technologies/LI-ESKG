//! One exclusive private research question. No identity assignment capability.
//! The host owns the durable journal, authorized values and independent head.
//! Retain the lease through the protected use of any returned value.

use std::collections::BTreeSet;

use li_core::dependence::{Projection, wire};
use li_core::partition::Selection;
use li_core::population::{Budget, PopulationPin};
use li_core::scoped::Ref;
use li_inference::population::general::{Method, Request, Run, infer};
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

/// Opaque, non-publishable handle. Only a typed solve can create one.
#[derive(Clone)]
pub struct Receipt {
    header: Header,
    ordinal: usize,
    input: Digest,
    outcome: Digest,
    seal: Digest,
}
impl Receipt {
    /// Sequence number starting at one, independent of event time.
    pub fn ordinal(&self) -> usize {
        self.ordinal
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
        allowed(live())?;
        let retry = self.admit(lease, p)?;
        let h = &p.header;
        let head = self.entries.last().map(Receipt::seal);
        let input = lease.extract(p)?;
        if input.order != h.observations ||
            input.projection.len() > wire::MAX_INPUT
        {
            return Err(Error::Invalid);
        }
        let pin = digest(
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
        .ok_or(Error::Invalid)?;
        if retry.is_some_and(|r| r.input != pin) {
            return Err(Error::Conflict);
        }
        allowed(live() && lease.allow(h) && lease.approved(p, &pin))?;
        let projection: Projection =
            wire::decode(&input.projection).map_err(|_| Error::Invalid)?;
        if projection.observations.rows.len() != input.order.len() {
            return Err(Error::Invalid);
        }
        let law = projection
            .compile_checked(&live)
            .map_err(|_| Error::Invalid)?;
        let request = Request {
            method: p.method,
            selection: p.selection,
            budget: p.budget,
            queries: &p.queries,
            guides: &p.guides,
        };
        let run = infer(&law, &request, &live).map_err(|_| Error::Invalid)?;
        let outcome = digest(
            Domain::Outcome,
            &(
                &run.report,
                &run.masses,
                &run.scenarios,
                run.proposed_splits,
                run.proposed_merges,
                run.accepted_splits,
                run.accepted_merges,
                law.total_offset(),
            ),
        )
        .ok_or(Error::Invalid)?;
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
