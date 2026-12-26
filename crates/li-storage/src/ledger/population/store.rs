//! Exclusive transactional store. Validate every event before indexing it.
use li_core::CommitVersion;
use li_core::scoped::Ref;
use serde::{Deserialize, Serialize};

use super::super::proposals::codec;
use super::model::commitment;
use super::{CommitResult, Error, Revision};
use crate::KvBackend;
use crate::keys::ColumnFamily;
use crate::postcard_adapter::serialize;
use crate::traits::KvOp;

const COLUMN: ColumnFamily = ColumnFamily::ResolutionLedger;
pub(super) const MAX_EVENT: usize = 32 << 20;
const MAX_TOTAL: usize = 128 << 20;
const MAX_COUNT: u64 = 4096;

#[derive(Default, Serialize, Deserialize, PartialEq)]
struct Head {
    version: CommitVersion,
    chain: [u8; 32],
}

fn key(prefix: &[u8], version: CommitVersion) -> Vec<u8> {
    let mut key = prefix.to_vec();
    key.extend_from_slice(&version.get().to_be_bytes());
    key
}

pub(super) struct Entry {
    pub version: CommitVersion,
    pub digest: [u8; 32],
    pub proposal: std::sync::Arc<Revision>,
}

pub(super) struct Store<B> {
    pub backend: B,
    prefix: Vec<u8>,
    head: Head,
    entries: Vec<Entry>,
    bytes: usize,
    fenced: bool,
}

impl<B: KvBackend> Store<B> {
    pub fn open(backend: B, scope: &Ref) -> Result<Self, Error> {
        #[derive(Serialize)]
        struct View<'a>(#[serde(with = "codec::reference")] &'a Ref);
        let pin = serialize(&View(scope)).map_err(|_| Error::Storage)?;
        let mut prefix = b"li/population/v1/".to_vec();
        prefix.extend_from_slice(blake3::hash(&pin).as_bytes());
        let mut end = prefix.clone();
        prefix.push(b'/');
        end.push(b'0');
        let mut store = Self {
            backend,
            prefix,
            head: Head::default(),
            entries: vec![],
            bytes: 0,
            fenced: false,
        };
        let header = key(&store.prefix, CommitVersion::ZERO);
        let expected = match store
            .backend
            .get(COLUMN, &header)
            .map_err(|_| Error::Storage)?
        {
            None => Head::default(),
            Some(bytes) if bytes.len() <= 42 => {
                let head: Head = postcard::from_bytes(&bytes)
                    .map_err(|_| Error::Storage)?;
                if head.version == CommitVersion::ZERO ||
                    serialize(&head).map_err(|_| Error::Storage)? != bytes
                {
                    return Err(Error::Storage);
                }
                head
            },
            _ => return Err(Error::Storage),
        };
        if expected.version.get() > MAX_COUNT {
            return Err(Error::Limit);
        }
        store.empty(&store.prefix, &header)?;
        let mut after = header;
        after.push(0);
        for i in 1..=expected.version.get() {
            let version = CommitVersion::new(i);
            let k = key(&store.prefix, version);
            store.empty(&after, &k)?;
            let bytes = store
                .backend
                .get(COLUMN, &k)
                .map_err(|_| Error::Storage)?
                .ok_or(Error::Storage)?;
            let (head, size) = store.advance(version, &bytes)?;
            let proposal = std::sync::Arc::new(
                postcard::from_bytes::<Revision>(&bytes)
                    .map_err(|_| Error::Storage)?,
            );
            if proposal.manifest.generation.scope() != scope ||
                proposal.encode()? != bytes
            {
                return Err(Error::Storage);
            }
            let digest = commitment(&bytes);
            if store.prepare(&proposal, digest)?.replayed {
                return Err(Error::Storage);
            }
            store.entries.push(Entry {
                version,
                digest,
                proposal,
            });
            store.head = head;
            store.bytes = size;
            after = k;
            after.push(0);
        }
        store.empty(&after, &end)?;
        if store.head != expected {
            return Err(Error::Storage);
        }
        Ok(store)
    }

    fn empty(&self, first: &[u8], end: &[u8]) -> Result<(), Error> {
        if self
            .backend
            .has_key_in_range(COLUMN, first, end)
            .map_err(|_| Error::Storage)?
        {
            Err(Error::Storage)
        } else {
            Ok(())
        }
    }

    fn advance(
        &self,
        version: CommitVersion,
        bytes: &[u8],
    ) -> Result<(Head, usize), Error> {
        let size = self.bytes.checked_add(bytes.len()).ok_or(Error::Limit)?;
        if bytes.len() > MAX_EVENT ||
            size > MAX_TOTAL ||
            version.get() > MAX_COUNT
        {
            return Err(Error::Limit);
        }
        let chain = *blake3::Hasher::new()
            .update(&self.prefix)
            .update(&self.head.chain)
            .update(&version.get().to_be_bytes())
            .update(bytes)
            .finalize()
            .as_bytes();
        Ok((Head { version, chain }, size))
    }

    pub fn history(&self) -> Result<&[Entry], Error> {
        if self.fenced {
            Err(Error::Storage)
        } else {
            Ok(&self.entries)
        }
    }

    pub fn version(&self) -> Result<CommitVersion, Error> {
        self.history()?;
        Ok(self.head.version)
    }

    fn prepare(
        &self,
        p: &Revision,
        digest: [u8; 32],
    ) -> Result<CommitResult, Error> {
        let m = &p.manifest;
        let entries = self.history()?;
        if let Some(old) = entries
            .iter()
            .find(|r| r.proposal.manifest.operation.key() == m.operation.key())
        {
            if old.digest != digest {
                return Err(Error::Conflict);
            }
            return Ok(CommitResult {
                version: old.version,
                replayed: true,
            });
        }
        let previous = entries
            .iter()
            .rev()
            .map(|r| &r.proposal.manifest)
            .find(|r| r.question == m.question);
        if previous.map(|r| &r.operation) != m.previous.as_ref() {
            return Err(Error::Stale);
        }
        Ok(CommitResult {
            version: self.head.version.checked_next().ok_or(Error::Limit)?,
            replayed: false,
        })
    }

    pub fn commit(
        &mut self,
        proposal: std::sync::Arc<Revision>,
        bytes: Vec<u8>,
        digest: [u8; 32],
    ) -> Result<CommitResult, Error> {
        let result = self.prepare(&proposal, digest)?;
        if !result.replayed {
            let version = result.version;
            let (head, size) = self.advance(version, &bytes)?;
            let ops = [
                KvOp::Put {
                    cf: COLUMN,
                    key: key(&self.prefix, version),
                    value: bytes,
                },
                KvOp::Put {
                    cf: COLUMN,
                    key: key(&self.prefix, CommitVersion::ZERO),
                    value: serialize(&head).map_err(|_| Error::Storage)?,
                },
            ];
            self.fenced = true;
            self.backend
                .apply_transaction(&ops)
                .map_err(|_| Error::Storage)?;
            self.entries.push(Entry {
                version,
                digest,
                proposal,
            });
            self.bytes = size;
            self.head = head;
            self.fenced = false;
        }
        Ok(result)
    }
}
