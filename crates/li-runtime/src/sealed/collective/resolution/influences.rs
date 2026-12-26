//! Stable direct audit mentions. Whole-generation approval is mandatory.

use li_factors::admission::Model;

use super::{Failure, Ref};

pub(super) fn ordered(model: &Model) -> Result<Box<[Ref]>, Failure> {
    let p = model.projection();
    let mut reads = Vec::new();
    let mut add = |r: &Ref| -> Result<(), Failure> {
        if reads.len() >= 4096 {
            return Err(Failure::Capacity);
        }
        reads.try_reserve(1).map_err(|_| Failure::Capacity)?;
        reads.push(r.clone());
        Ok(())
    };
    for item in &p.observations {
        add(&item.observation)?;
        for (alias, target) in &item.aliases {
            add(alias)?;
            add(target)?;
        }
    }
    for relation in &p.relations {
        add(&relation.variable)?;
        add(&relation.predicate)?;
        for r in &relation.roles {
            add(r)?;
        }
    }
    for (selector, root) in &p.origins {
        add(selector)?;
        add(root)?;
    }
    for (factor, decl) in &p.declarations {
        add(factor)?;
        add(&decl.model)?;
        for r in decl.axes.iter().chain(&decl.roots) {
            add(r)?;
        }
    }
    for ((_, observation), aliases) in model.proposals() {
        add(observation)?;
        for alias in aliases {
            add(alias)?;
        }
    }
    Ok(reads.into_boxed_slice())
}
