//! Ordered commitments for an already authorized, complete journal export.
//!
//! The trusted issuer seals the original bytes inside the transfer fence.
//! Neither block names nor a matching digest grant access. The caller must
//! authenticate the manifest and authorize every read under the same tenant,
//! revision, purpose, flow, source dependencies and revocation boundary.

use super::Error;

/// Fixed chunk layout of the `li/identity-blocks/v1` profile.
pub const BLOCK_BYTES: usize = 16 * 1024;
// An event of at most 8 MiB plus bounded profile and revision framing.
const MAX_BYTES: usize = super::store::MAX_EVENT + 128;

/// An immutable reference to a single ordered sequence. Always resolve the
/// trusted instance from the host, never from untrusted block metadata.
pub struct Manifest {
    width: usize,
    bytes: usize,
    digest: blake3::Hash,
    blocks: Vec<blake3::Hash>,
}

impl Manifest {
    /// Commit to the exact original serialization including all alternatives.
    ///
    /// # Errors
    /// Refuses empty, oversized and unaffordable manifests.
    pub fn seal(archive: &[u8]) -> Result<Self, Error> {
        Self::bounded(archive, BLOCK_BYTES, MAX_BYTES)
    }

    pub(in crate::ledger) fn bounded(
        archive: &[u8],
        width: usize,
        maximum: usize,
    ) -> Result<Self, Error> {
        if width == 0 || !(1..=maximum).contains(&archive.len()) {
            return Err(Error::Limit);
        }
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(archive.len().div_ceil(width))
            .map_err(|_| Error::Limit)?;
        blocks.extend(archive.chunks(width).map(blake3::hash));
        Ok(Self {
            width,
            bytes: archive.len(),
            digest: blake3::hash(archive),
            blocks,
        })
    }

    /// Byte length including the original profile and journal coordinate.
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// BLAKE3 of the entire unchanged archive.
    pub const fn digest(&self) -> blake3::Hash {
        self.digest
    }

    /// Content references in transport order. Identical blocks may repeat.
    pub fn blocks(&self) -> &[blake3::Hash] {
        &self.blocks
    }

    /// Recover privately under the enclosing read and release authority.
    /// No partial bytes escape. Iterate at most the approved count plus one.
    ///
    /// # Errors
    /// Refuses a missing, reordered, changed, extra or incorrectly sized
    /// block and any allocation failure. On error discard the whole read.
    pub fn recover<'a>(
        &self,
        input: impl IntoIterator<Item = &'a [u8]>,
    ) -> Result<Vec<u8>, Error> {
        let mut blocks = input.into_iter();
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(self.bytes)
            .map_err(|_| Error::Limit)?;
        for expected in &self.blocks {
            let part = blocks.next().ok_or(Error::Invalid)?;
            if part.len() != (self.bytes - bytes.len()).min(self.width) ||
                blake3::hash(part) != *expected
            {
                return Err(Error::Invalid);
            }
            bytes.extend_from_slice(part);
        }
        if blocks.next().is_some() ||
            bytes.len() != self.bytes ||
            blake3::hash(&bytes) != self.digest
        {
            return Err(Error::Invalid);
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_boundaries_and_repeated_blocks() -> Result<(), Error> {
        assert!(Manifest::seal(&[]).is_err());
        let bytes = vec![19; MAX_BYTES + 1];
        assert!(Manifest::seal(&bytes).is_err());
        for len in
            [1, BLOCK_BYTES, BLOCK_BYTES + 1, 2 * BLOCK_BYTES, MAX_BYTES]
        {
            let input = bytes.get(..len).ok_or(Error::Limit)?;
            let manifest = Manifest::seal(input)?;
            assert_eq!(manifest.recover(input.chunks(BLOCK_BYTES))?, input);
            assert!(
                manifest.recover(input.chunks(BLOCK_BYTES - 1)).is_err() ||
                    len == 1
            );
        }
        Ok(())
    }
}
