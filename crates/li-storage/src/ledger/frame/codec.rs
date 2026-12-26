//! L/2 versioned frame. Big-endian integers. A u32 body length
//! precedes magic, version, tenant, incarnation, sequence, epoch, previous
//! BLAKE3 digest, u32 payload length and payload. The trailing 32-byte
//! BLAKE3 digest covers the entire prefix and body. Tag 1 fixes reference
//! kinds positionally to operation, scope, generation and observations.
//! Each reference carries four issuer tokens, key and revision. All tokens
//! use u16 byte lengths and UTF-8. Tenant is shared by the entire frame.
//! L/2.1 inserts a full definition pin between bundle and member count.
//! Its exact bytes must match the independent trusted generation.

use std::io::Read;

use li_core::scoped::{Generation, Issuer, Kind, Ref};

use super::{Anchor, FrameError, Phase};
mod resolution;
use crate::ledger::acceptance::Accepted;

fn magic(anchor: &Anchor) -> &'static [u8; 6] {
    if anchor.resolutions {
        b"LIAF\x02\x02"
    } else if anchor.generation.is_some() {
        b"LIAF\x02\x01"
    } else {
        b"LIAF\x02\x00"
    }
}

const ACCEPTED: u8 = 1;
const RESOLVED: u8 = 2;
const MAX_BODY: usize = 1 << 20;
pub(super) const MAX_MEMBERS: usize = 4096;

fn token(output: &mut Vec<u8>, value: &str) -> Result<(), FrameError> {
    let len = u16::try_from(value.len()).map_err(|_| FrameError::Limit)?;
    output.extend_from_slice(&len.to_be_bytes());
    output.extend_from_slice(value.as_bytes());
    Ok(())
}

fn reference(output: &mut Vec<u8>, pin: &Ref) -> Result<(), FrameError> {
    let (owner, installation, workspace, collection) = pin.issuer().parts();
    for field in [
        owner,
        installation,
        workspace,
        collection,
        pin.key(),
        pin.revision(),
    ] {
        token(output, field)?;
    }
    if output.len() > MAX_BODY {
        return Err(FrameError::Limit);
    }
    Ok(())
}

fn definition(generation: &Generation) -> Result<Vec<u8>, FrameError> {
    let fields = generation.definition().ok_or(FrameError::Invalid)?.fields();
    let mut bytes = Vec::new();
    reference(&mut bytes, &fields.source)?;
    for value in [
        fields.namespace,
        fields.ontology,
        fields.version,
        fields.symbol_kind,
        fields.symbol_key,
        fields.generation,
        fields.deployment,
        fields.profile,
    ] {
        token(&mut bytes, value)?;
    }
    bytes.extend_from_slice(&fields.archive);
    bytes.extend_from_slice(&fields.compiled);
    bytes.extend_from_slice(&fields.required.to_be_bytes());
    reference(&mut bytes, &fields.evidence)?;
    Ok(bytes)
}

pub(super) fn encode(
    anchor: &Anchor,
    record: &Accepted,
    phase: &Phase,
) -> Result<(Vec<u8>, [u8; 32]), FrameError> {
    let tag = match phase {
        Phase::Accept(_) => ACCEPTED,
        Phase::Resolve(_) if anchor.resolutions => RESOLVED,
        _ => return Err(FrameError::Invalid),
    };
    let mut payload = vec![tag];
    reference(&mut payload, &record.operation)?;
    reference(&mut payload, record.generation.scope())?;
    reference(&mut payload, record.generation.bundle())?;
    if let Some(trusted) = &anchor.generation {
        payload.extend_from_slice(&definition(trusted)?);
    }
    let count =
        u32::try_from(record.members.len()).map_err(|_| FrameError::Limit)?;
    payload.extend_from_slice(&count.to_be_bytes());
    for member in &record.members {
        reference(&mut payload, member)?;
    }

    if anchor.resolutions {
        resolution::encode(&mut payload, phase)?;
    }
    let mut frame = vec![0; 4];
    frame.extend_from_slice(magic(anchor));
    token(&mut frame, anchor.scope.tenant())?;
    frame.extend_from_slice(&anchor.incarnation.get().to_be_bytes());
    frame.extend_from_slice(&record.version.get().to_be_bytes());
    frame.extend_from_slice(&anchor.epoch.to_be_bytes());
    frame.extend_from_slice(&anchor.digest);
    let len = u32::try_from(payload.len()).map_err(|_| FrameError::Limit)?;
    frame.extend_from_slice(&len.to_be_bytes());
    frame.extend_from_slice(&payload);
    let size = frame
        .len()
        .checked_sub(4)
        .filter(|len| *len <= MAX_BODY)
        .ok_or(FrameError::Limit)?;
    let len = u32::try_from(size).map_err(|_| FrameError::Limit)?;
    frame
        .get_mut(..4)
        .ok_or(FrameError::Invalid)?
        .copy_from_slice(&len.to_be_bytes());
    let digest = *blake3::hash(&frame).as_bytes();
    frame.extend_from_slice(&digest);
    Ok((frame, digest))
}

struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8], FrameError> {
        let (part, rest) =
            self.0.split_at_checked(len).ok_or(FrameError::Invalid)?;
        self.0 = rest;
        Ok(part)
    }

    fn fixed<const N: usize>(&mut self) -> Result<[u8; N], FrameError> {
        self.take(N)?.try_into().map_err(|_| FrameError::Invalid)
    }

    fn length(&mut self) -> Result<usize, FrameError> {
        usize::try_from(u32::from_be_bytes(self.fixed()?))
            .map_err(|_| FrameError::Limit)
    }

    fn token(&mut self) -> Result<&'a str, FrameError> {
        let len = usize::from(u16::from_be_bytes(self.fixed()?));
        if !(1..=256).contains(&len) {
            return Err(FrameError::Invalid);
        }
        std::str::from_utf8(self.take(len)?).map_err(|_| FrameError::Invalid)
    }

    fn pin(&mut self, tenant: &str, kind: Kind) -> Result<Ref, FrameError> {
        let issuer = Issuer::new(
            self.token()?,
            self.token()?,
            self.token()?,
            self.token()?,
        )
        .map_err(|_| FrameError::Invalid)?;
        Ref::new(tenant, issuer, kind, self.token()?, self.token()?)
            .map_err(|_| FrameError::Invalid)
    }
}

pub(super) fn decode(
    source: &mut std::io::Take<impl Read>,
    prior: &Anchor,
    max_epoch: u64,
    max_members: usize,
) -> Result<(Accepted, Phase, Anchor), FrameError> {
    let mut prefix = [0; 4];
    source.read_exact(&mut prefix)?;
    let body_bytes = u32::from_be_bytes(prefix);
    let size = usize::try_from(body_bytes).map_err(|_| FrameError::Limit)?;
    if size > MAX_BODY || u64::from(body_bytes) + 32 > source.limit() {
        return Err(FrameError::Limit);
    }
    let mut body = vec![0; size];
    source.read_exact(&mut body)?;
    let mut digest = [0; 32];
    source.read_exact(&mut digest)?;
    let mut hasher = blake3::Hasher::new();
    if hasher.update(&prefix).update(&body).finalize().as_bytes() != &digest {
        return Err(FrameError::Invalid);
    }

    let mut cursor = Cursor(&body);
    let tenant = prior.scope.tenant();
    if cursor.take(magic(prior).len())? != magic(prior) ||
        cursor.token()? != tenant ||
        u64::from_be_bytes(cursor.fixed()?) != prior.incarnation.get()
    {
        return Err(FrameError::Invalid);
    }
    let sequence = u64::from_be_bytes(cursor.fixed()?);
    let epoch = u64::from_be_bytes(cursor.fixed()?);
    if !crate::ledger::checks::follows(
        prior.sequence,
        sequence,
        prior.epoch,
        epoch,
        max_epoch,
    ) || cursor.fixed::<32>()? != prior.digest
    {
        return Err(FrameError::Invalid);
    }
    if cursor.length()? != cursor.0.len() {
        return Err(FrameError::Invalid);
    }
    let [tag] = cursor.fixed::<1>()?;
    if tag != ACCEPTED && !(prior.resolutions && tag == RESOLVED) {
        return Err(FrameError::Invalid);
    }
    let operation = cursor.pin(tenant, Kind::Operation)?;
    let generation = Generation::new(
        cursor.pin(tenant, Kind::Scope)?,
        cursor.pin(tenant, Kind::Generation)?,
    )
    .map_err(|_| FrameError::Invalid)?;
    let generation = if let Some(trusted) = &prior.generation {
        let expected = definition(trusted)?;
        if generation.scope() != trusted.scope() ||
            generation.bundle() != trusted.bundle() ||
            cursor.take(expected.len())? != expected
        {
            return Err(FrameError::Untrusted);
        }
        trusted.clone()
    } else {
        generation
    };
    let count = cursor.length()?;
    if count == 0 || count > max_members || count > MAX_MEMBERS {
        return Err(FrameError::Limit);
    }
    let mut members = Vec::new();
    for _ in 0..count {
        members.push(cursor.pin(tenant, Kind::Observation)?);
    }
    let phase = if prior.resolutions {
        resolution::decode(&mut cursor, tenant, &members, tag == RESOLVED)?
    } else {
        Phase::Accept(None)
    };
    if !cursor.0.is_empty() {
        return Err(FrameError::Invalid);
    }
    let record = Accepted {
        version: li_core::CommitVersion::new(sequence),
        operation,
        generation,
        members: members.into_boxed_slice(),
    };
    Ok((
        record,
        phase,
        Anchor {
            sequence,
            epoch,
            digest,
            ..prior.clone()
        },
    ))
}
