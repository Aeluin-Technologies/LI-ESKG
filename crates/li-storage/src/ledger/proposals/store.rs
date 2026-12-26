//! Single-owner proposal records and delivery receipts, sharing the
//! resolution ledger backend. The head and next event commit atomically.
//! A digest chain detects accidental edits, not rollback by a hostile owner.

use std::sync::Arc;

use li_core::CommitVersion;
use li_core::scoped::Ref;
use serde::{Deserialize, Serialize};

use super::timeline::History;
use super::{CommitResult, Error, Proposal};
use crate::KvBackend;
use crate::keys::ColumnFamily;
use crate::postcard_adapter::serialize;
use crate::traits::KvOp;

const COLUMN: ColumnFamily = ColumnFamily::ResolutionLedger;
pub(super) const MAX_EVENT: usize = 8 << 20;
const MAX_BYTES: usize = 64 << 20;
const MAX_EVENTS: u64 = 65536;

#[derive(Default, Serialize, Deserialize, PartialEq)]
struct Head {
    version: CommitVersion,
    digest: [u8; 32],
}

#[derive(Serialize, Deserialize)]
enum Event<P> {
    Revision(P),
    Receipt(CommitVersion),
}

fn prefix(scope: &Ref) -> Result<Vec<u8>, Error> {
    #[derive(Serialize)]
    struct View<'a>(#[serde(with = "super::codec::reference")] &'a Ref);
    let mut key = b"li/proposal/v1/".to_vec();
    let pin = serialize(&View(scope)).map_err(|_| Error::Storage)?;
    key.extend_from_slice(blake3::hash(&pin).as_bytes());
    Ok(key)
}

fn key(prefix: &[u8], version: CommitVersion) -> Vec<u8> {
    let mut key = prefix.to_vec();
    key.extend_from_slice(&version.get().to_be_bytes());
    key
}

// Shortest exclusive end of the scope's bytewise prefix, carrying over
// trailing 0xff bytes without ever probing the adjacent scope.
fn prefix_end(prefix: &[u8]) -> Result<Vec<u8>, Error> {
    let mut end = prefix.to_vec();
    while let Some(last) = end.pop() {
        if let Some(next) = last.checked_add(1) {
            end.push(next);
            return Ok(end);
        }
    }
    Err(Error::Storage)
}

fn decode<T: serde::de::DeserializeOwned + Serialize>(
    bytes: &[u8],
) -> Result<T, Error> {
    let (value, rest) =
        postcard::take_from_bytes::<T>(bytes).map_err(|_| Error::Storage)?;
    if !rest.is_empty() ||
        serialize(&value).map_err(|_| Error::Storage)? != bytes
    {
        return Err(Error::Storage);
    }
    Ok(value)
}

pub(super) struct Store<B> {
    pub(super) backend: B,
    prefix: Vec<u8>,
    head: Head,
    history: History,
    bytes: usize,
    fenced: bool,
}

impl<B: KvBackend> Store<B> {
    pub(super) fn open(backend: B, scope: &Ref) -> Result<Self, Error> {
        let prefix = prefix(scope)?;
        let mut store = Store {
            backend,
            prefix,
            history: History::default(),
            head: Head::default(),
            bytes: 0,
            fenced: false,
        };
        let expected = match store.read(CommitVersion::ZERO)? {
            Some(bytes) if bytes.len() <= 42 => decode::<Head>(&bytes)?,
            None => Head::default(),
            _ => return Err(Error::Storage),
        };
        if expected.version.get() > MAX_EVENTS {
            return Err(Error::Limit);
        }
        for number in 1..=expected.version.get() {
            let version = CommitVersion::new(number);
            let bytes = store.read(version)?.ok_or(Error::Storage)?;
            let (head, size) = store.advance(version, &bytes)?;
            match decode::<Event<Box<Proposal>>>(&bytes)? {
                Event::Revision(p) => {
                    p.validate(scope)?;
                    let prepared = store.history.prepare(&p)?;
                    if prepared.replayed || prepared.version != version {
                        return Err(Error::Storage);
                    }
                    reserve(version, size, store.history.reserved_after(&p))?;
                    store.history.publish(version, Arc::from(p));
                },
                Event::Receipt(revision) => {
                    let prepared = store.history.delivery(revision)?;
                    if prepared.replayed || prepared.version != version {
                        return Err(Error::Storage);
                    }
                    store.history.confirm(revision, version)?;
                },
            }
            store.head = head;
            store.bytes = size;
        }
        // A missing next slot alone cannot exclude a later orphan. Appending
        // a zero byte gives the immediate bytewise successor of the last key.
        let mut first = key(&store.prefix, expected.version);
        first.push(0);
        if store.head != expected ||
            store
                .backend
                .has_key_in_range(COLUMN, &first, &prefix_end(&store.prefix)?)
                .map_err(|_| Error::Storage)?
        {
            return Err(Error::Storage);
        }
        Ok(store)
    }

    fn read(&self, version: CommitVersion) -> Result<Option<Vec<u8>>, Error> {
        self.backend
            .get(COLUMN, &key(&self.prefix, version))
            .map_err(|_| Error::Storage)
    }

    pub(super) fn history(&self) -> Result<&History, Error> {
        if self.fenced {
            Err(Error::Storage)
        } else {
            Ok(&self.history)
        }
    }

    pub(super) fn commit(
        &mut self,
        proposal: Arc<Proposal>,
    ) -> Result<CommitResult, Error> {
        let result = self.history()?.prepare(&proposal)?;
        if !result.replayed {
            let event = serialize(&Event::Revision(proposal.as_ref()))
                .map_err(|_| Error::Storage)?;
            let size =
                self.bytes.checked_add(event.len()).ok_or(Error::Limit)?;
            reserve(
                result.version,
                size,
                self.history.reserved_after(&proposal),
            )?;
            self.append(result.version, event)?;
            self.history.publish(result.version, proposal);
            self.fenced = false;
        }
        Ok(result)
    }

    pub(super) fn deliver(
        &mut self,
        revision: CommitVersion,
        apply: impl FnOnce() -> bool,
    ) -> Result<CommitResult, Error> {
        let result = self.history()?.delivery(revision)?;
        if !result.replayed {
            let event = serialize(&Event::<&Proposal>::Receipt(revision))
                .map_err(|_| Error::Storage)?;
            // Refuse capacity exhaustion before invoking the external sink.
            self.advance(result.version, &event)?;
            if !apply() {
                return Err(Error::Delivery);
            }
            self.append(result.version, event)?;
            self.history.confirm(revision, result.version)?;
            self.fenced = false;
        }
        Ok(result)
    }

    fn advance(
        &self,
        version: CommitVersion,
        event: &[u8],
    ) -> Result<(Head, usize), Error> {
        let size = self.bytes.checked_add(event.len()).ok_or(Error::Limit)?;
        if size > MAX_BYTES ||
            version.get() > MAX_EVENTS ||
            event.len() > MAX_EVENT
        {
            return Err(Error::Limit);
        }
        let digest = *blake3::Hasher::new()
            .update(&self.prefix)
            .update(&self.head.digest)
            .update(&version.get().to_be_bytes())
            .update(event)
            .finalize()
            .as_bytes();
        Ok((Head { version, digest }, size))
    }

    fn append(
        &mut self,
        version: CommitVersion,
        event: Vec<u8>,
    ) -> Result<(), Error> {
        let (head, size) = self.advance(version, &event)?;
        let ops = [
            KvOp::Put {
                cf: COLUMN,
                key: key(&self.prefix, version),
                value: event,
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
        self.head = head;
        self.bytes = size;
        Ok(())
    }
}

// One sequence slot and at most one postcard variant tag plus a u64
// varint per outstanding receipt. A full history can still drain its outbox.
fn reserve(
    version: CommitVersion,
    size: usize,
    receipts: usize,
) -> Result<(), Error> {
    let bytes = receipts.checked_mul(11).ok_or(Error::Limit)?;
    let count = u64::try_from(receipts).map_err(|_| Error::Limit)?;
    if size > MAX_BYTES.saturating_sub(bytes) ||
        version.get() > MAX_EVENTS.saturating_sub(count)
    {
        return Err(Error::Limit);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scope_end_carries_past_maximal_digest_bytes() -> Result<(), Error> {
        assert_eq!(prefix_end(&[3, 255, 255])?, vec![4]);
        assert_eq!(prefix_end(&[3, 254])?, vec![3, 255]);
        assert_eq!(prefix_end(&[255]), Err(Error::Storage));
        Ok(())
    }

    #[test]
    fn unrelated_appends_cannot_strand_a_receipt() -> Result<(), Error> {
        let penultimate = CommitVersion::new(MAX_EVENTS - 1);
        let maximum = serialize(&Event::<&Proposal>::Receipt(
            CommitVersion::new(u64::MAX),
        ))
        .map_err(|_| Error::Storage)?
        .len();
        reserve(penultimate, MAX_BYTES - maximum, 1)?;
        assert_eq!(
            reserve(penultimate, MAX_BYTES - maximum + 1, 1),
            Err(Error::Limit)
        );
        assert_eq!(reserve(penultimate, 0, 2), Err(Error::Limit));
        reserve(CommitVersion::new(MAX_EVENTS), MAX_BYTES, 0)
    }
}
