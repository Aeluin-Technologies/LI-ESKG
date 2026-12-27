//! Exhaustive conditional support and flow tests on unordered partitions.
use std::cell::Cell;

use li_core::partition::{Prior, Profile, Selection};
use li_core::population::Budget;

use super::super::super::study::{Observation, Schedule, run_with_schedule};
use super::super::{Method, Rates, Request, start_chain};
use super::*;

fn request() -> Request<'static> {
    Request {
        method: Method::Collapsed,
        selection: Selection {
            profile: Profile::StandardEntityResolution,
            prior: Prior::MicroEp {
                lambda_ppm: 1_000_000,
                discount_ppm: 0,
            },
        },
        queries: &[(0, 1)],
        guides: &[],
        budget: Budget {
            chains: 4,
            burn: 4,
            draws: 16,
            seed: 20261228,
            work: 100_000_000_000,
            bytes: 536870912,
        },
    }
}

// Direct products of rising factorials independent of incremental counters,
// prior tables and the log-space predictive.
fn weight(rows: &[literal::Row], labels: &[usize]) -> f64 {
    let mut result = 1.;
    let mut sizes = BTreeMap::new();
    let mut present = BTreeMap::new();
    let mut counts = BTreeMap::new();
    for (&slot, row) in labels.iter().zip(rows) {
        let size = sizes.entry(slot).or_insert(0usize);
        result *= if *size == 0 { rows.len() } else { *size } as f64;
        *size += 1;
        for (f, item) in row.iter().enumerate() {
            if let Some(atom) = item {
                let total = present.entry((slot, f)).or_insert(0usize);
                let c = counts.entry((slot, f, atom.key)).or_insert(0usize);
                result *= (atom.base + *c as f64) / (1 + *total) as f64;
                *total += 1;
                *c += 1;
            }
        }
    }
    result
}

fn enumerate(n: usize) -> Vec<Vec<usize>> {
    let mut worlds = vec![vec![0]];
    for _ in 1..n {
        let mut next = Vec::new();
        for w in worlds {
            let count = w.iter().copied().max().unwrap_or_default() + 1;
            for x in 0..=count {
                let mut v = w.clone();
                v.push(x);
                next.push(v);
            }
        }
        worlds = next;
    }
    worlds
}

// Compare equivalence relations on S and on the complement of A.
fn compatible(z: &[usize], w: &[usize], s: &[usize], a: &[usize]) -> bool {
    for (i, (x, y)) in z.iter().zip(w).enumerate() {
        for (j, (u, v)) in z.iter().zip(w).enumerate() {
            if ((s.contains(&i) && s.contains(&j)) ||
                (!a.contains(&i) && !a.contains(&j))) &&
                ((x == u) != (y == v))
            {
                return false;
            }
        }
    }
    true
}

#[test]
fn conditional_support_and_reverse_flows() -> Fallible<()> {
    let r = request();
    let training = [[Some(String::from("a")), Some(String::from("b"))]];
    let raw = [
        [Some("λ"), Some("b")],
        [Some("λ"), None],
        [Some("λ"), Some("")],
        [Some("λ"), Some("b")],
        [None, Some("b")],
        [Some("a"), Some("")],
    ];
    let input = raw.map(|row| row.map(|x| x.map(String::from)));
    let (law, rows) = literal::compile(&training, &input, &|| true)?;
    let rates = Rates::new(r.selection.prior, rows.len())?;
    let mut state = Workspace::new(&law, &r, &rates, &rows, &[])?;
    let mut rng = Stream(0);
    let worlds = enumerate(rows.len());
    assert_eq!(worlds.len(), 203);
    let mut flows = BTreeMap::new();
    for z in &worlds {
        for f in 0..2 {
            state.labels.clone_from(z);
            let mut expected = BTreeMap::<_, Vec<usize>>::new();
            for (i, (&label, row)) in z.iter().zip(&raw).enumerate() {
                if let Some(value) = at(row, f)? {
                    expected.entry((value, label)).or_default().push(i);
                }
            }
            let candidates = classes(&state, f, &|| true)?;
            assert_eq!(
                candidates.len(),
                expected.values().filter(|v| v.len() >= 2).count()
            );
            for group in candidates {
                let a = group.members.clone();
                assert!(expected.values().any(|v| v == &a));
                let x = at(&at(&raw, at(&a, 0)?)?, f)?;
                let s: Vec<usize> = raw
                    .iter()
                    .enumerate()
                    .filter_map(|(i, row)| {
                        (row.get(f) == Some(&x)).then_some(i)
                    })
                    .collect();
                let support: BTreeMap<_, _> = worlds
                    .iter()
                    .filter(|w| compatible(z, w, &s, &a))
                    .map(|w| (w.clone(), weight(&rows, w)))
                    .collect();
                let total: f64 = support.values().sum();
                state.labels.clone_from(z);
                state.reset(&law, 0, &mut rng)?;
                let (_, incoming) = detach(&mut state, &group)?;
                let d = destinations(
                    &mut state,
                    f,
                    group.key,
                    &incoming,
                    &|| true,
                )?;
                let mut count = 0;
                let mut sum = 0.;
                for (slot, &mass) in state.mass.iter().enumerate() {
                    if mass == 0. {
                        continue;
                    }
                    for &i in &a {
                        *at_mut(&mut state.labels, i)? = slot;
                    }
                    let w = state.canonical()?;
                    let p = mass / (1. + d.rest);
                    assert!(
                        (p - support.get(&w).ok_or(Invalid)? / total).abs() <
                            1e-10
                    );
                    let flow = p * support.get(z).ok_or(Invalid)? / total;
                    assert!(
                        flows
                            .insert((f, a.clone(), z.clone(), w), flow)
                            .is_none()
                    );
                    sum += p;
                    count += 1;
                }
                assert_eq!(count, support.len());
                assert!((sum - 1.).abs() < 1e-10);
            }
        }
    }
    assert!(flows.len() > worlds.len());
    for ((f, a, z, w), value) in &flows {
        let reverse = flows
            .get(&(*f, a.clone(), w.clone(), z.clone()))
            .ok_or(Invalid)?;
        assert!((value - reverse).abs() < 1e-10);
    }
    Ok(())
}

#[test]
fn cap_empty_complement_and_matched_starts() -> Fallible<()> {
    let r = request();
    for n in [2, 6, 7, 8] {
        let input = vec![[Some(String::new()), None]; n];
        let (law, rows) = literal::compile(&input, &input, &|| true)?;
        let rates = Rates::new(r.selection.prior, n)?;
        let mut state = Workspace::new(&law, &r, &rates, &rows, &[])?;
        let mut rng = Stream(0);
        for chain in 0..8 {
            start_chain(&mut state, chain, &mut rng, Some(1234))?;
            let start = (state.labels.clone(), state.order.clone(), rng.0);
            rng.shuffle(&mut state.order)?;
            start_chain(&mut state, chain, &mut rng, Some(1234))?;
            assert_eq!(
                start,
                (state.labels.clone(), state.order.clone(), rng.0)
            );
        }
        state.labels.fill(n - 1);
        state.reset(&law, 0, &mut rng)?;
        let mut stats = Statistics::default();
        sweep(&mut state, 0, &mut rng, &mut stats, &|| true)?;
        assert_eq!(stats.updates.iter().sum::<usize>(), usize::from(n <= 6));
        assert_eq!(stats.changes, [0; 5]);
        assert_eq!(state.canonical()?, vec![0; n]);
    }
    Ok(())
}

#[test]
fn withdrawal_during_both_passes() -> Fallible<()> {
    let r = request();
    let rows = vec![[Some(String::from("a")), None]; 8];
    for arm in [Schedule::Double, Schedule::Field] {
        for stop in [20, 24, 32, 55, 120, 350] {
            let calls = Cell::new(0);
            let result = run_with_schedule(
                Observation::LiteralUrnV1(&rows, &rows),
                &r,
                &[0],
                Some(arm),
                || {
                    let n = calls.get();
                    calls.set(n + 1);
                    n < stop
                },
            );
            assert!(matches!(
                result,
                Err(crate::finite::SolveError::Cancelled)
            ));
            assert_eq!(calls.get(), stop + 1);
        }
    }
    Ok(())
}
