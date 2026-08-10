//! Binding-owned H3 candidate index and calibrated spatial factor provider.

use std::collections::HashMap;
use std::sync::Arc;

use h3o::{CellIndex, LatLng, Resolution};
use li_core::IdentityId;
use li_model::SpatialComponent;
use parking_lot::RwLock;
use pyo3::prelude::*;

use crate::core::PyGeoPoint;
use crate::errors::value_error;

const MAX_GRID_DISK_CELLS: u64 = 1_000_000;

#[derive(Debug, Clone, Copy)]
struct IndexedIdentity {
    cell: CellIndex,
    spatial: SpatialComponent,
}

#[derive(Debug)]
struct H3State {
    cells: HashMap<CellIndex, Vec<IdentityId>>,
    identities: HashMap<IdentityId, IndexedIdentity>,
}

#[derive(Debug)]
pub(crate) struct H3Index {
    resolution: Resolution,
    ring_size: u32,
    state: RwLock<H3State>,
}

impl H3Index {
    fn new(resolution: u8, ring_size: u32) -> Result<Self, String> {
        let resolution = Resolution::try_from(resolution)
            .map_err(|error| error.to_string())?;
        if h3o::max_grid_disk_size(ring_size) > MAX_GRID_DISK_CELLS {
            return Err(format!(
                "H3 ring would scan more than {MAX_GRID_DISK_CELLS} cells"
            ));
        }
        Ok(Self {
            resolution,
            ring_size,
            state: RwLock::new(H3State {
                cells: HashMap::new(),
                identities: HashMap::new(),
            }),
        })
    }

    fn cell(
        &self,
        latitude: f64,
        longitude: f64,
    ) -> Result<CellIndex, String> {
        let coordinate = LatLng::new(latitude, longitude)
            .map_err(|error| error.to_string())?;
        Ok(coordinate.to_cell(self.resolution))
    }

    pub(crate) fn register(
        &self,
        identity: IdentityId,
        spatial: SpatialComponent,
    ) -> Result<CellIndex, String> {
        let cell =
            self.cell(spatial.position.latitude, spatial.position.longitude)?;
        let mut state = self.state.write();
        let old = state
            .identities
            .insert(identity, IndexedIdentity { cell, spatial });
        if let Some(old) = old &&
            let Some(identities) = state.cells.get_mut(&old.cell)
        {
            identities.retain(|candidate| *candidate != identity);
            if identities.is_empty() {
                state.cells.remove(&old.cell);
            }
        }
        state.cells.entry(cell).or_default().push(identity);
        Ok(cell)
    }

    fn remove(&self, identity: IdentityId) -> bool {
        let mut state = self.state.write();
        let Some(indexed) = state.identities.remove(&identity) else {
            return false;
        };
        if let Some(identities) = state.cells.get_mut(&indexed.cell) {
            identities.retain(|candidate| *candidate != identity);
            if identities.is_empty() {
                state.cells.remove(&indexed.cell);
            }
        }
        true
    }

    fn candidates(&self, spatial: SpatialComponent) -> Vec<IdentityId> {
        let Ok(origin) =
            self.cell(spatial.position.latitude, spatial.position.longitude)
        else {
            return Vec::new();
        };
        let state = self.state.read();
        origin
            .grid_disk::<Vec<_>>(self.ring_size)
            .into_iter()
            .filter_map(|cell| state.cells.get(&cell))
            .flatten()
            .copied()
            .collect()
    }

    fn spatial(&self, identity: IdentityId) -> Option<SpatialComponent> {
        self.state
            .read()
            .identities
            .get(&identity)
            .map(|indexed| indexed.spatial)
    }

    fn len(&self) -> usize {
        self.state.read().identities.len()
    }
}

/// Thread-safe H3 index used by the asynchronous resolver.
#[pyclass(
    name = "H3CandidateIndex",
    frozen,
    module = "licorne",
    skip_from_py_object
)]
#[derive(Debug, Clone)]
pub struct PyH3CandidateIndex {
    pub(crate) inner: Arc<H3Index>,
}

impl PyH3CandidateIndex {
    pub(crate) fn create(resolution: u8, ring_size: u32) -> PyResult<Self> {
        Ok(Self {
            inner: Arc::new(
                H3Index::new(resolution, ring_size).map_err(value_error)?,
            ),
        })
    }
}

#[pymethods]
impl PyH3CandidateIndex {
    /// Creates an H3 index at resolution `0..=15` and grid-disk radius `k`.
    #[new]
    #[pyo3(signature = (resolution=9, ring_size=1))]
    fn new(resolution: u8, ring_size: u32) -> PyResult<Self> {
        Self::create(resolution, ring_size)
    }

    /// Inserts or relocates an identity and returns its 64-bit H3 cell.
    #[pyo3(signature = (identity_id, point, accuracy_meters=0.0))]
    fn register(
        &self,
        identity_id: u64,
        point: PyRef<'_, PyGeoPoint>,
        accuracy_meters: f64,
    ) -> PyResult<u64> {
        let spatial = SpatialComponent::try_new(point.inner, accuracy_meters)
            .map_err(value_error)?;
        self.inner
            .register(IdentityId(identity_id), spatial)
            .map(u64::from)
            .map_err(value_error)
    }

    /// Removes an identity if it is currently indexed.
    fn remove(&self, identity_id: u64) -> bool {
        self.inner.remove(IdentityId(identity_id))
    }

    /// Returns candidate identity IDs in the configured H3 grid disk.
    #[pyo3(signature = (point, accuracy_meters=0.0))]
    fn query(
        &self,
        point: PyRef<'_, PyGeoPoint>,
        accuracy_meters: f64,
    ) -> PyResult<Vec<u64>> {
        let spatial = SpatialComponent::try_new(point.inner, accuracy_meters)
            .map_err(value_error)?;
        Ok(self
            .inner
            .candidates(spatial)
            .into_iter()
            .map(|identity| identity.0)
            .collect())
    }

    /// Returns the indexed spatial summary for one identity.
    fn get(
        &self,
        identity_id: u64,
    ) -> Option<crate::core::PySpatialComponent> {
        self.inner
            .spatial(IdentityId(identity_id))
            .map(|inner| crate::core::PySpatialComponent { inner })
    }

    /// Returns the H3 cell containing a point.
    fn cell(&self, point: PyRef<'_, PyGeoPoint>) -> PyResult<u64> {
        self.inner
            .cell(point.inner.latitude, point.inner.longitude)
            .map(u64::from)
            .map_err(value_error)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

#[cfg(test)]
mod tests {
    use li_model::GeoPoint;

    use super::*;

    #[test]
    fn h3_registration_query_and_relocation_are_consistent()
    -> Result<(), Box<dyn std::error::Error>> {
        let index = H3Index::new(9, 1)?;
        let london = SpatialComponent::try_new(
            GeoPoint::try_new(51.5074, -0.1278, None)?,
            10.0,
        )?;
        let paris = SpatialComponent::try_new(
            GeoPoint::try_new(48.8566, 2.3522, None)?,
            10.0,
        )?;
        index.register(IdentityId(1), london)?;
        assert_eq!(index.candidates(london), vec![IdentityId(1)]);
        index.register(IdentityId(1), paris)?;
        assert!(index.candidates(london).is_empty());
        assert_eq!(index.candidates(paris), vec![IdentityId(1)]);
        assert!(index.remove(IdentityId(1)));
        assert!(!index.remove(IdentityId(1)));
        Ok(())
    }

    #[test]
    fn h3_configuration_rejects_unbounded_grid_disks() {
        assert!(H3Index::new(9, u32::MAX).is_err());
    }
}
