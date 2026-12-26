//! Versioned statistical declarations. No inference or identity allocation.
use serde::{Deserialize, Serialize};

use crate::scoped::{Kind, Ref, ScopeError};

/// Population intent. Only explicit compatible selections may run.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Profile {
    /// Default for declared record linkage. No implied estimator.
    #[default]
    StandardEntityResolution,
    /// Large blocks are plausible.
    GeneralClustering,
    /// Source restrictions require a dedicated model.
    MultiFileLinkage,
    /// Requires event time, persistent state and a transition law.
    LongitudinalIdentity,
    /// A named, explicitly parameterized registered law.
    CustomPartitionModel,
}

/// Revision identifiers include the parameterization, not just the family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "family", deny_unknown_fields)]
pub enum Prior {
    /// Dirichlet process at zero discount, Pitman–Yor otherwise.
    #[serde(rename = "ep-v1")]
    EwensPitman {
        /// Concentration in millionths.
        theta_ppm: u32,
        /// Discount in millionths, strictly below one.
        discount_ppm: u32,
    },
    /// Fixed-roster Ewens–Pitman with theta = lambda times roster size.
    #[serde(rename = "mep-v1")]
    MicroEp {
        /// Positive concentration per record in millionths.
        lambda_ppm: u32,
        /// Discount in millionths.
        discount_ppm: u32,
    },
    /// Exchangeable sequence of clusters with geometric sizes.
    #[serde(rename = "esc-geometric-v1")]
    Esc {
        /// Probability of ending a cluster in millionths.
        success_ppm: u32,
    },
    /// Poisson number of clusters with geometric sizes, conditioned on n.
    #[serde(rename = "kolchin-geometric-v1")]
    Kolchin {
        /// Prior mean count per record in millionths.
        rate_ppm: u32,
        /// Probability of ending a cluster in millionths.
        success_ppm: u32,
    },
    /// Historical conditional law with the complete frozen predecessor matrix.
    #[serde(rename = "ordered-v1")]
    Ordered,
    /// Historical log weight per block stored as exact binary64 bits.
    #[serde(rename = "block-v1")]
    Block {
        /// Original bit pattern including signed zero.
        bits: u64,
    },
}

/// How the prior changes when the authorized set evolves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Evolution {
    /// The restricted larger prior reproduces the old prior.
    ProjectiveAppend,
    /// Even the old prior changes on resize.
    NonProjectiveRosterUpdate,
    /// Only meaningful on the declared population.
    FixedPopulation,
    /// A frozen prefix is meaningful only in the original sequence.
    OrderSensitive,
    /// Requires a distinct event-time transition model.
    TemporalStateTransition,
}

/// Statistical properties describe the prior alone, before observations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Properties {
    /// Invariance under permutations at a fixed size.
    pub exchangeable: bool,
    /// Consistency under arbitrary restriction to earlier roster sizes.
    pub projective: bool,
    /// Positive microclustering claim for this configured family.
    pub microclustering: bool,
    /// The meaning of row order is part of the law.
    pub order_sensitive: bool,
    /// Admissible incremental behavior.
    pub evolution: Evolution,
    /// Size mechanism, independent of evidence.
    pub sizes: &'static str,
}

impl Prior {
    /// Properties are derived by the registry. Never trust a caller's flags.
    pub fn properties(self) -> Properties {
        use Evolution::*;
        let (evolution, microclustering, sizes) = match self {
            Self::EwensPitman { .. } => {
                (ProjectiveAppend, false, "size reinforcement")
            },
            Self::MicroEp { .. } => (
                NonProjectiveRosterUpdate,
                true,
                "roster-scaled concentration",
            ),
            Self::Esc { .. } => {
                (NonProjectiveRosterUpdate, true, "geometric renewal")
            },
            Self::Kolchin { .. } => (
                NonProjectiveRosterUpdate,
                true,
                "Poisson count and geometric sizes",
            ),
            Self::Ordered => (OrderSensitive, false, "predecessor choices"),
            Self::Block { .. } => {
                (FixedPopulation, false, "constant reward per block")
            },
        };
        Properties {
            exchangeable: evolution != OrderSensitive,
            projective: evolution == ProjectiveAppend,
            microclustering,
            order_sensitive: evolution == OrderSensitive,
            evolution,
            sizes,
        }
    }
}

/// A request without an explicit family has no inference or publication route.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Selection {
    /// Intended use, bound at authorization time.
    pub profile: Profile,
    /// Complete version and parameters.
    pub prior: Prior,
}

impl Selection {
    /// Validate parameters and family/profile compatibility.
    pub fn valid(self) -> bool {
        let valid = match self.prior {
            Prior::EwensPitman {
                theta_ppm: x,
                discount_ppm: d,
            } |
            Prior::MicroEp {
                lambda_ppm: x,
                discount_ppm: d,
            } => x > 0 && d < 1_000_000,
            Prior::Esc { success_ppm: p } => (1..1_000_000).contains(&p),
            Prior::Kolchin {
                rate_ppm,
                success_ppm: p,
            } => rate_ppm > 0 && (1..1_000_000).contains(&p),
            Prior::Ordered => true,
            Prior::Block { bits } => f64::from_bits(bits).is_finite(),
        };
        valid &&
            match self.profile {
                Profile::StandardEntityResolution => {
                    self.prior.properties().microclustering
                },
                Profile::GeneralClustering => {
                    matches!(self.prior, Prior::EwensPitman { .. })
                },
                Profile::CustomPartitionModel => true,
                Profile::MultiFileLinkage | Profile::LongitudinalIdentity => {
                    false
                },
            }
    }

    /// The historical block law belongs only to the compatibility route.
    pub fn legacy(weight: f64) -> Self {
        Self {
            profile: Profile::CustomPartitionModel,
            prior: Prior::Block {
                bits: weight.to_bits(),
            },
        }
    }
}

/// Immutable statistical dependency carried by the existing proposal wire.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPin {
    /// Complete profile and parameterization.
    pub selection: Selection,
    /// Number of observations determining the prior.
    pub n: usize,
    /// Independently checked evolution contract.
    pub evolution: Evolution,
}

impl ModelPin {
    /// Reserved model namespace and contract version.
    pub const KEY: &'static str = "li/partition-model/v1";

    /// Reject mismatched versions, roster sizes and order-dependent evidence
    /// in the unordered journal. The compact ordered API has no write port.
    pub fn new(selection: Selection, n: usize) -> Result<Self, ScopeError> {
        if !selection.valid() ||
            !(1..=256).contains(&n) ||
            selection.prior == Prior::Ordered
        {
            return Err(ScopeError);
        }
        Ok(Self {
            selection,
            n,
            evolution: selection.prior.properties().evolution,
        })
    }

    /// Bind one canonical JSON revision to its authorized namespace.
    pub fn reference(self, scope: &Ref) -> Result<Ref, ScopeError> {
        if Self::new(self.selection, self.n)? != self ||
            scope.kind() != Kind::Scope
        {
            return Err(ScopeError);
        }
        let value = serde_json::to_string(&self).map_err(|_| ScopeError)?;
        Ref::new(
            scope.tenant(),
            scope.issuer().clone(),
            Kind::Model,
            Self::KEY,
            &value,
        )
    }

    /// Decode exactly one canonical scoped model. Reject forged properties.
    pub fn read(
        value: &Ref,
        scope: &Ref,
        n: usize,
    ) -> Result<Self, ScopeError> {
        let pin: Self =
            serde_json::from_str(value.revision()).map_err(|_| ScopeError)?;
        if pin.n != n || &pin.reference(scope)? != value {
            return Err(ScopeError);
        }
        Ok(pin)
    }
}

/// Discover all versioned routes. Derive wire keys from validated variant
/// shapes so discovery never supplies parameter values or chooses a family.
pub fn catalog() -> Result<serde_json::Value, ScopeError> {
    use Profile::*;
    use serde_json::json;
    let profiles = [
        StandardEntityResolution,
        GeneralClustering,
        MultiFileLinkage,
        LongitudinalIdentity,
        CustomPartitionModel,
    ];
    let mut families = Vec::new();
    for prior in [
        Prior::EwensPitman {
            theta_ppm: 1,
            discount_ppm: 0,
        },
        Prior::MicroEp {
            lambda_ppm: 1,
            discount_ppm: 0,
        },
        Prior::Esc { success_ppm: 1 },
        Prior::Kolchin {
            rate_ppm: 1,
            success_ppm: 1,
        },
        Prior::Ordered,
        Prior::Block { bits: 0 },
    ] {
        let mut wire = serde_json::to_value(prior).map_err(|_| ScopeError)?;
        let fields = wire.as_object_mut().ok_or(ScopeError)?;
        let id = fields.remove("family").ok_or(ScopeError)?;
        let parameters = fields.keys().collect::<Vec<_>>();
        let supported = profiles
            .iter()
            .copied()
            .filter(|&profile| Selection { profile, prior }.valid())
            .collect::<Vec<_>>();
        let route = match prior {
            Prior::Ordered => "ordered_panel",
            Prior::Block { .. } => "legacy",
            _ => "experimental",
        };
        families.push(json!({
            "family": id,
            "parameters": parameters,
            "profiles": supported,
            "properties": prior.properties(),
            "route": route,
        }));
    }
    Ok(json!({
        "version": 1,
        "profiles": profiles,
        "default_profile": Profile::default(),
        "default_family": null,
        "families": families,
    }))
}
