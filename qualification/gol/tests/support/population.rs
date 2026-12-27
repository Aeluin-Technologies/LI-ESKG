//! A separately provisioned Cedar view. The authorized operation is
//! reconstructed independently of anything offered to a journal.
use li_core::partition::{Prior, Profile, Selection};
use li_core::population::{Budget, PopulationPin};
use li_core::scoped::{Generation, Kind};
use li_inference::population::sample;
use li_storage::ledger::population::{Access, Authority, Manifest, Revision};
use li_storage::ledger::proposals::Right;

use super::owner::allows;
use super::{Owner, Test, fixture, reference};

pub(crate) struct PopulationOwner {
    pub(crate) reviewed: Revision,
    pub(crate) gate: Owner,
}

impl PopulationOwner {
    pub(crate) fn independent() -> Test<Self> {
        let p = fixture()?;
        let mut gate = Owner::new(&p)?;
        let scope = p.generation.scope().clone();
        let selection = Selection {
            profile: Profile::default(),
            prior: Prior::MicroEp {
                lambda_ppm: 500_000,
                discount_ppm: 500_000,
            },
        };
        let n = 504;
        let model = PopulationPin::new(selection, n)?.reference(&scope)?;
        let budget = Budget {
            chains: 2,
            burn: 4,
            draws: 64,
            seed: 857,
            work: 100_000_000,
            bytes: 8 << 20,
        };
        let basis = p.basis;
        let s = basis.scores.first().ok_or("score")?;
        let candidates = vec![(0, 1)];
        let background = -0.5;
        let report = sample(
            selection,
            n,
            background,
            &[(0, 1, s.log_potential)],
            &candidates,
            budget,
            || true,
        )?;
        let mut assignment = vec![None; n];
        assignment[0] = Some(0);
        let definition =
            p.generation.definition().ok_or("fixture definition")?;
        let generation = Generation::new(
            scope,
            reference("tenantA", Kind::Generation, "full-panel")?,
        )?
        .with_definition(
            definition.clone(),
            "gol-scientific-read-v1",
            1,
        )?;
        let manifest = Manifest {
            generation,
            question: p.question,
            operation: p.operation,
            previous: None,
            valid_from: 0,
            valid_until: 100,
            observations: (0..n)
                .map(|i| {
                    reference("tenantA", Kind::Observation, &format!("r-{i}"))
                })
                .collect::<Test<Vec<_>>>()?,
            existing: vec![reference("tenantA", Kind::Identity, "anchor")?],
            assignment,
            model,
            background,
            budget,
        };
        let reviewed = Revision {
            manifest,
            basis,
            candidates,
            report,
            unresolved: vec![503],
            noise: vec![503],
        };
        reviewed.validate()?;
        // Roster of roots for the GOL ScientificRead fixture only. All
        // access checks below compare the actual full scientific record.
        gate.approved.observations = reviewed.manifest.observations.clone();
        gate.approved
            .basis
            .dependencies
            .extend(reviewed.manifest.existing.iter().cloned());
        gate.approved
            .basis
            .dependencies
            .push(reviewed.manifest.model.clone());
        gate.expected_roots = 508;
        Ok(Self { reviewed, gate })
    }
}
impl Authority for &PopulationOwner {
    fn with_access<T>(
        &self,
        access: Access<'_>,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        let p = &self.reviewed;
        let m = &p.manifest;
        let read_only =
            matches!(&access, Access::Recover(_) | Access::History(_));
        let exact = match access {
            Access::Recover(s) | Access::History(s) => {
                s == m.generation.scope()
            },
            Access::Extract(r) => r == m,
            Access::Influence(r, b) => r == m && b == &p.basis,
            Access::Publish(r, d) | Access::Replay(r, d) => {
                r == p && d == p.digest().ok()?
            },
            Access::Transfer(e) => {
                e.revision.get() == 1 &&
                    e.proposal == p &&
                    e.digest == p.digest().ok()?
            },
        };
        if !exact {
            return None;
        }
        let active = self.gate.current.try_borrow().ok()?;
        for right in [Right::Read, Right::Contribute, Right::Influence] {
            if (!read_only || right == Right::Read) &&
                !allows(&active, right).ok()?
            {
                return None;
            }
        }
        Some(action())
    }
}
