//! Python adapters for the authoritative host graph and standards projector.

use std::sync::Arc;

use li_core::{
    CommitVersion, DecisionId, EventId, HostNodeId, HostRelation,
    MaterializationId, PhysicalNodeId, SemanticNodeId, StateId,
};
use li_model::{
    AuthoritativeHostGraph, HostSchemaProfile, InteroperabilityProjector,
    RdfProfile,
};
use pyo3::prelude::*;

use crate::errors::value_error;

/// Petgraph-backed authoritative host graph with typed endpoint validation.
#[pyclass(name = "HostGraph", module = "licorne")]
pub struct PyHostGraph {
    inner: AuthoritativeHostGraph,
}

#[pymethods]
impl PyHostGraph {
    /// Creates a host graph with six deployment-native predicates.
    #[new]
    #[pyo3(signature = (
        predicates,
        *,
        node_capacity=0,
        edge_capacity=0
    ))]
    fn new(
        predicates: Vec<String>,
        node_capacity: usize,
        edge_capacity: usize,
    ) -> PyResult<Self> {
        let exact: [String; 6] = predicates.try_into().map_err(|_| {
            value_error("predicates must contain exactly six values")
        })?;
        let profile = HostSchemaProfile::new(exact.map(Arc::<str>::from))
            .map_err(value_error)?;
        Ok(Self {
            inner: AuthoritativeHostGraph::with_capacity(
                profile,
                node_capacity,
                edge_capacity,
            ),
        })
    }

    /// Adds a typed host node (`state`, `event`, `physical`, or `semantic`).
    fn add_node(&mut self, kind: &str, id: u64) -> PyResult<()> {
        self.inner
            .add_node(host_node(kind, id)?)
            .map(|_| ())
            .map_err(value_error)
    }

    /// Materializes a type-safe native relation idempotently.
    fn materialize(
        &mut self,
        role: &str,
        source_id: u64,
        target_id: u64,
        decision_id: u64,
        commit_version: u64,
        materialization_id: u64,
    ) -> PyResult<String> {
        let relation = host_relation(role, source_id, target_id)?;
        self.inner
            .materialize(
                relation,
                DecisionId(decision_id),
                CommitVersion::new(commit_version),
                MaterializationId(materialization_id),
            )
            .map(|outcome| format!("{outcome:?}"))
            .map_err(value_error)
    }

    #[getter]
    /// Returns the number of typed authoritative host nodes.
    fn node_count(&self) -> usize {
        self.inner.node_count()
    }

    #[getter]
    /// Returns the number of accepted native host relations.
    fn edge_count(&self) -> usize {
        self.inner.edge_count()
    }
}

fn host_node(kind: &str, id: u64) -> PyResult<HostNodeId> {
    match kind {
        "state" => Ok(HostNodeId::State(StateId(id))),
        "event" => Ok(HostNodeId::Event(EventId(id))),
        "physical" => Ok(HostNodeId::Physical(PhysicalNodeId(id))),
        "semantic" => Ok(HostNodeId::Semantic(SemanticNodeId(id))),
        _ => Err(value_error(
            "node kind must be state, event, physical, or semantic",
        )),
    }
}

fn host_relation(
    role: &str,
    source_id: u64,
    target_id: u64,
) -> PyResult<HostRelation> {
    match role {
        "triggers" => Ok(HostRelation::Triggers {
            state: StateId(source_id),
            event: EventId(target_id),
        }),
        "leads_to" => Ok(HostRelation::LeadsTo {
            event: EventId(source_id),
            state: StateId(target_id),
        }),
        "evolution" => Ok(HostRelation::Evolution {
            from: StateId(source_id),
            to: StateId(target_id),
        }),
        "contain" => Ok(HostRelation::Contain {
            container: EventId(source_id),
            contained: EventId(target_id),
        }),
        "occur" => Ok(HostRelation::Occur {
            event: EventId(source_id),
            physical: PhysicalNodeId(target_id),
        }),
        "influence" => Ok(HostRelation::Influence {
            event: EventId(source_id),
            physical: PhysicalNodeId(target_id),
        }),
        _ => Err(value_error(
            "role must be triggers, leads_to, evolution, contain, occur, or influence",
        )),
    }
}

/// RDF 1.1/1.2, PROV-O, nanopublication, and SHACL projector.
#[pyclass(name = "InteroperabilityProjector", frozen, module = "licorne")]
pub struct PyInteroperabilityProjector {
    inner: InteroperabilityProjector,
}

#[pymethods]
impl PyInteroperabilityProjector {
    /// Creates a standards projector for an absolute base IRI and RDF profile.
    #[new]
    #[pyo3(signature = (base_iri, rdf_profile="1.2"))]
    fn new(base_iri: String, rdf_profile: &str) -> PyResult<Self> {
        let profile = match rdf_profile {
            "1.1" => RdfProfile::Rdf11,
            "1.2" => RdfProfile::Rdf12,
            _ => return Err(value_error("rdf_profile must be 1.1 or 1.2")),
        };
        Ok(Self {
            inner: InteroperabilityProjector::new(base_iri, profile)
                .map_err(value_error)?,
        })
    }

    /// Returns the baseline SHACL shapes for LI-ESKG exchange records.
    fn shacl(&self) -> PyResult<String> {
        let mut output = String::new();
        self.inner.write_shacl(&mut output).map_err(value_error)?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_relation_parser_enforces_endpoint_role() {
        assert!(host_relation("occur", 1, 2).is_ok());
        assert!(host_relation("custom", 1, 2).is_err());
    }

    #[test]
    fn projector_binding_rejects_relative_iris() {
        assert!(
            PyInteroperabilityProjector::new("relative".into(), "1.2")
                .is_err()
        );
    }
}
