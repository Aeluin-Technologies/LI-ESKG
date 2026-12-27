//! # LI-ESKG domain primitives
//!
//! This crate contains the pure mathematical definitions, algebraic data
//! types, and core primitives of the Latent Identity Event-State Knowledge
//! Graph (LI-ESKG) framework.

#![deny(unsafe_code, missing_docs)]

pub mod channels;
pub mod command;
pub mod decision;
pub mod dependence;
pub mod evidence;
pub mod history;
pub mod host;
pub mod identity;
pub mod ids;
pub mod inference;
pub mod likelihood;
pub mod observation;
pub mod partition;
pub mod population;
pub mod probability;
pub mod scoped;
pub mod truth;

pub use command::*;
pub use decision::*;
pub use evidence::*;
pub use history::*;
pub use host::*;
pub use identity::*;
pub use ids::*;
pub use inference::*;
pub use observation::*;
pub use probability::*;
