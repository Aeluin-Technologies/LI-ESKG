//! One-way scientific transfer of an entire independently approved revision.
//! The caller must enforce live authorization through sealing, block reads,
//! verification and release. A valid hash alone confers no authority.
use li_core::CommitVersion;
use serde::Deserialize;

use super::store::MAX_EVENT;
use super::{Error, Exchange, PROFILE, Revision};
use crate::ledger::proposals::blocks::Manifest;
use crate::postcard_adapter::serialize;

/// Transport subtype of the GOL IdentityHypothesis contract.
pub const TRANSPORT: &str = "li/population-blocks/v1";
/// Maximum data bytes per block. The nominal GOL record carries hashes only.
pub const BLOCK_BYTES: usize = 64 * 1024;

/// Trusted reader-side descriptor. Never build it from the offered bytes.
pub struct Archive(Manifest);

impl Archive {
    /// Seal a separately authenticated revision in its transfer fence.
    pub fn seal(view: Exchange<'_>) -> Result<Self, Error> {
        if view.profile != PROFILE ||
            view.revision == CommitVersion::ZERO ||
            view.proposal.digest()? != view.digest
        {
            return Err(Error::Invalid);
        }
        let wire = serialize(&view).map_err(|_| Error::Invalid)?;
        Ok(Self(Manifest::bounded(
            &wire,
            BLOCK_BYTES,
            MAX_EVENT + 128,
        )?))
    }

    /// Byte count, complete archive digest and ordered block references.
    pub fn descriptor(&self) -> (usize, blake3::Hash, &[blake3::Hash]) {
        (self.0.bytes(), self.0.digest(), self.0.blocks())
    }

    /// Verify every block against the trusted archive and revalidate the
    /// entire canonical profile before exposing any probabilistic result.
    pub fn recover<'a>(
        &self,
        blocks: impl IntoIterator<Item = &'a [u8]>,
    ) -> Result<Hypotheses, Error> {
        let bytes = self.0.recover(blocks)?;
        let h: Wire =
            postcard::from_bytes(&bytes).map_err(|_| Error::Invalid)?;
        if h.profile != PROFILE ||
            h.revision == CommitVersion::ZERO ||
            h.proposal.digest()? != h.digest ||
            serialize(&h).map_err(|_| Error::Invalid)? != bytes
        {
            return Err(Error::Invalid);
        }
        Ok(Hypotheses(h))
    }
}

/// A verified scientific hypothesis cut. No conversion to a host assertion.
/// Callers still need independent read and release authority.
pub struct Hypotheses(Wire);

#[derive(Deserialize, serde::Serialize)]
struct Wire {
    profile: String,
    revision: CommitVersion,
    proposal: Revision,
    digest: [u8; 32],
}

impl Hypotheses {
    /// Transaction coordinate, distinct from the event-time interval.
    pub fn revision(&self) -> CommitVersion {
        self.0.revision
    }

    /// Full dependencies, evidence, calibration limits and empirical law.
    pub fn proposal(&self) -> &Revision {
        &self.0.proposal
    }

    /// Preserve repeats and equal Monte Carlo mass. Log target scores
    /// never normalize the observed support. Convergence is uncertified.
    pub fn draws(&self) -> impl ExactSizeIterator<Item = (&[usize], f64)> {
        let draws = &self.0.proposal.report.worlds;
        let weight = 1. / draws.len() as f64;
        draws.iter().map(move |z| (z.as_slice(), weight))
    }
}
