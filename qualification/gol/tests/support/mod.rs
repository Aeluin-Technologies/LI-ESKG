//! Test adapters for a single independently provisioned synthetic view.

mod owner;
pub(super) mod population;
mod science;

pub(super) use owner::{Owner, Test, fixture, reference};
pub(super) use science::{
    consume, consume_blocks, consume_population, contract,
};
