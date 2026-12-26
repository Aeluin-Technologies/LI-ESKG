//! L/2.2 suffix. Both phases carry an optional predecessor and review
//! basis. Resolutions add binary64 values in sealed order and counted
//! direct reads, each tagged with its reference kind.
use li_core::Probability;
use li_core::scoped::{Kind, Ref};

use super::{Cursor, FrameError, Phase, reference};
use crate::ledger::frame::history::MAX_INFLUENCES;
use crate::ledger::frame::{Correction, Outcome};

const KINDS: [Kind; 11] = [
    Kind::Observation,
    Kind::Payload,
    Kind::Root,
    Kind::Scope,
    Kind::Generation,
    Kind::Definition,
    Kind::Operation,
    Kind::Model,
    Kind::Factor,
    Kind::Identity,
    Kind::Relation,
];

pub(super) fn encode(
    payload: &mut Vec<u8>,
    phase: &Phase,
) -> Result<(), FrameError> {
    if let Some(c) = phase.correction() {
        payload.push(1);
        reference(payload, &c.predecessor)?;
        reference(payload, &c.basis)?;
    } else {
        payload.push(0);
    }
    if let Phase::Resolve(outcome) = phase {
        for (_, p) in &outcome.members {
            payload.extend_from_slice(&p.value().to_be_bytes());
        }
        let count = u32::try_from(outcome.influences.len())
            .map_err(|_| FrameError::Limit)?;
        payload.extend_from_slice(&count.to_be_bytes());
        for pin in &outcome.influences {
            let tag = KINDS
                .iter()
                .position(|k| *k == pin.kind())
                .ok_or(FrameError::Invalid)?;
            payload
                .push(u8::try_from(tag + 1).map_err(|_| FrameError::Invalid)?);
            reference(payload, pin)?;
        }
    }
    Ok(())
}

pub(super) fn decode(
    cursor: &mut Cursor<'_>,
    tenant: &str,
    members: &[Ref],
    resolved: bool,
) -> Result<Phase, FrameError> {
    let correction = match cursor.fixed::<1>()? {
        [0] => None,
        [1] => Some(Correction {
            predecessor: cursor.pin(tenant, Kind::Operation)?,
            basis: cursor.pin(tenant, Kind::Payload)?,
        }),
        _ => return Err(FrameError::Invalid),
    };
    if !resolved {
        return Ok(Phase::Accept(correction));
    }
    let mut pairs = Vec::new();
    for member in members {
        let value = f64::from_be_bytes(cursor.fixed()?);
        if value.is_sign_negative() {
            return Err(FrameError::Invalid);
        }
        pairs.push((
            member.clone(),
            Probability::try_new(value).map_err(|_| FrameError::Invalid)?,
        ));
    }
    let count = cursor.length()?;
    if count == 0 || count > MAX_INFLUENCES {
        return Err(FrameError::Limit);
    }
    let mut influences = Vec::new();
    for _ in 0..count {
        let [tag] = cursor.fixed::<1>()?;
        let kind = tag
            .checked_sub(1)
            .and_then(|i| KINDS.get(usize::from(i)))
            .ok_or(FrameError::Invalid)?;
        influences.push(cursor.pin(tenant, *kind)?);
    }
    Ok(Phase::Resolve(Outcome {
        members: pairs.into_boxed_slice(),
        influences: influences.into_boxed_slice(),
        correction,
    }))
}
