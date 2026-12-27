//! Strict wire types for a pre-authorized finite observation experiment.
use serde::{Deserialize, Serialize};

/// Pre-authorized design and measured rows, in roster order.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Observations {
    pub(super) schema: Vec<Field>,
    /// Rows have no persistent or external identifiers.
    pub rows: Vec<Row>,
}

/// One event in the projection.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    /// Local index of a source regime.
    pub source: usize,
    /// Local document-effect index.
    pub document: usize,
    /// Valid time in the declared integer ticks.
    pub time: i64,
    /// An absent report is different from any value.
    pub fields: Vec<Option<Value>>,
}

/// An entity archetype with a sequence of valid-time revisions.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Trajectory {
    pub(super) versions: Vec<Version>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Version {
    pub since: i64,
    pub fields: Vec<Value>,
}

/// One joint draw of all effects shared across rows.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    /// Failure probabilities, one per local document.
    pub documents: Vec<f64>,
    pub(super) sources: Vec<Source>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Source {
    pub bad: f64,
    pub stale: f64,
    pub error: Vec<f64>,
    pub absence: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Field {
    pub kind: Kind,
    pub mask: Mask,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) enum Mask {
    Mcar {
        absent: f64,
    },
    Mar {
        driver: usize,
        equals: Value,
        absent: f64,
    },
    Mnar {
        equals: Value,
        absent: f64,
    },
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) enum Kind {
    Category {
        mass: Vec<f64>,
    },
    Text {
        aliases: Vec<[String; 2]>,
    },
    Numeric {
        origin: i64,
        width: u32,
        bins: u32,
        decay: f64,
    },
    Time {
        origin: i64,
        width: u32,
        bins: u32,
        decay: f64,
        offset: i32,
    },
    Geographic {
        width: u32,
        height: u32,
        decay: f64,
    },
    Set {
        size: u32,
    },
    Relation {
        mass: Vec<f64>,
    },
    Multimodal {
        matrix: Vec<Vec<f64>>,
    },
}

/// A typed field value. Variant must match the pinned field schema.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub enum Value {
    /// Index in a finite categorical alphabet.
    Category(usize),
    /// Literal sequence of Unicode scalars.
    Text(String),
    /// Canonical tick or lower reporting edge.
    Numeric(i64),
    /// Canonical time or lower reporting edge.
    Time(i64),
    /// Pair of projected grid indices (x,y).
    Geographic([u32; 2]),
    /// Strictly increasing indices into a finite universe.
    Set(Vec<u32>),
    /// Class of an external anchor, frozen outside the current question.
    Relation(usize),
    /// Calibrated class in a versioned confusion matrix.
    Multimodal(usize),
}
