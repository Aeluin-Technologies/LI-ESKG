//! Bounded JSON envelope for private, preauthorized research interfaces.
//!
//! The first pass checks resource bounds and decoded object keys before
//! constructing typed vectors. Serde checks the complete JSON grammar and
//! each closed application schema on the second pass.

use std::collections::BTreeSet;
use std::io::{self, Write};

use serde::Serialize;
use serde::de::DeserializeOwned;

use super::ModelError;

/// Input ceiling in UTF-8 bytes.
pub const MAX_INPUT: usize = 16 * 1024 * 1024;
/// Encoded output ceiling in UTF-8 bytes.
pub const MAX_OUTPUT: usize = 256 * 1024 * 1024;
const MAX_DEPTH: usize = 32;
const MAX_NODES: usize = 2_100_000;
const MAX_LIST: usize = 524_288;
const MAX_KEYS: usize = 128;
const MAX_STRING: usize = 8192;

#[derive(Default)]
struct Frame {
    keys: Option<BTreeSet<String>>,
    commas: usize,
}

fn string_end(bytes: &[u8], start: usize) -> Result<usize, ModelError> {
    let mut i = start + 1;
    while i - start <= MAX_STRING {
        match bytes.get(i) {
            Some(b'"') => return Ok(i + 1),
            Some(b'\\') => i += 2,
            Some(_) => i += 1,
            None => break,
        }
    }
    Err(ModelError::Wire)
}

fn number_end(input: &str, start: usize) -> Result<usize, ModelError> {
    let mut i = start;
    while matches!(
        input.as_bytes().get(i),
        Some(b'0'..=b'9' | b'-' | b'+' | b'e' | b'E' | b'.')
    ) {
        i += 1;
        if i - start > 64 {
            return Err(ModelError::Wire);
        }
    }
    let text = input.get(start..i).ok_or(ModelError::Wire)?;
    let value = text.parse::<f64>().map_err(|_| ModelError::Wire)?;
    if !value.is_finite() ||
        (value == 0. &&
            text.bytes()
                .take_while(|&b| b != b'e' && b != b'E')
                .any(|b| matches!(b, b'1'..=b'9')))
    {
        return Err(ModelError::Wire);
    }
    Ok(i)
}

fn preflight(input: &str) -> Result<(), ModelError> {
    if input.len() > MAX_INPUT {
        return Err(ModelError::Wire);
    }
    let mut stack = Vec::<Frame>::new();
    let mut nodes = 0;
    let bytes = input.as_bytes();
    let mut i = 0;
    while let Some(&b) = bytes.get(i) {
        match b {
            b'{' | b'[' => {
                if stack.len() >= MAX_DEPTH {
                    return Err(ModelError::Wire);
                }
                stack.push(Frame {
                    keys: (b == b'{').then(BTreeSet::new),
                    commas: 0,
                });
                nodes += 1;
            },
            b'}' | b']' => {
                let frame = stack.pop().ok_or(ModelError::Wire)?;
                if frame.keys.is_some() != (b == b'}') {
                    return Err(ModelError::Wire);
                }
            },
            b',' => {
                let frame = stack.last_mut().ok_or(ModelError::Wire)?;
                frame.commas += 1;
                if frame.commas >= MAX_LIST {
                    return Err(ModelError::Wire);
                }
            },
            b'"' => {
                let end = string_end(bytes, i)?;
                let mut next = end;
                while bytes.get(next).is_some_and(u8::is_ascii_whitespace) {
                    next += 1;
                }
                if bytes.get(next) == Some(&b':') {
                    let keys = stack
                        .last_mut()
                        .and_then(|frame| frame.keys.as_mut())
                        .ok_or(ModelError::Wire)?;
                    if keys.len() >= MAX_KEYS || end - i > 256 {
                        return Err(ModelError::Wire);
                    }
                    let key = serde_json::from_str::<String>(
                        input.get(i..end).ok_or(ModelError::Wire)?,
                    )
                    .map_err(|_| ModelError::Wire)?;
                    if !keys.insert(key) {
                        return Err(ModelError::Wire);
                    }
                }
                nodes += 1;
                i = end - 1;
            },
            b'-' | b'0'..=b'9' => {
                i = number_end(input, i)? - 1;
                nodes += 1;
            },
            b't' | b'n' | b'f' => nodes += 1,
            _ => {},
        }
        if nodes > MAX_NODES {
            return Err(ModelError::Wire);
        }
        i += 1;
    }
    if !stack.is_empty() {
        return Err(ModelError::Wire);
    }
    Ok(())
}

/// Decode a closed typed request. Error text never includes input values.
pub fn decode<T: DeserializeOwned>(input: &str) -> Result<T, ModelError> {
    preflight(input)?;
    serde_json::from_str(input).map_err(|_| ModelError::Wire)
}

struct Limited {
    limit: usize,
    used: usize,
    buffer: Option<Vec<u8>>,
}

impl Write for Limited {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.limit - self.used {
            return Err(io::Error::other("output size exceeded"));
        }
        if let Some(buffer) = &mut self.buffer {
            buffer.extend_from_slice(bytes);
        }
        self.used += bytes.len();
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Measure the entire result before allocation. Callers must validate the
/// finiteness of domain floats before serialization.
pub fn encode<T: Serialize>(result: &T) -> Result<String, ModelError> {
    encode_bounded(result, MAX_OUTPUT)
}

/// Enforce a stricter per-route byte ceiling on both passes of the encoder.
/// The global ceiling applies even when the caller requests a larger limit.
pub fn encode_bounded<T: Serialize>(
    result: &T,
    limit: usize,
) -> Result<String, ModelError> {
    let mut out = Limited {
        limit: limit.min(MAX_OUTPUT),
        used: 0,
        buffer: None,
    };
    serde_json::to_writer(&mut out, result).map_err(|_| ModelError::Wire)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(out.used)
        .map_err(|_| ModelError::Wire)?;
    out.limit = out.used;
    out.used = 0;
    out.buffer = Some(bytes);
    serde_json::to_writer(&mut out, result).map_err(|_| ModelError::Wire)?;
    if out.used != out.limit {
        return Err(ModelError::Wire);
    }
    String::from_utf8(out.buffer.ok_or(ModelError::Wire)?)
        .map_err(|_| ModelError::Wire)
}
