//! Schedules over independent lanes running the real finite solver.

use super::super::*;

#[test]
fn sparse_maximum_retains_two_coupled_members_and_independent_noise()
-> Result<(), Error> {
    let p = sparse("1", 256)?;
    let mut journal = private(&p, 1)?;
    let lane = provision(&mut journal, &p, Pair::default(), Private)?;
    let op = lane.submit_batch(batch(&p, 1)?)?;
    let result = lane.await_result(&op, WAIT)?;
    let [first, second, rest @ ..] = result.as_slice() else {
        return Err("missing pair".into());
    };
    assert_eq!(rest.len(), 254);
    assert!((first.value() - 1.0).abs() < 1e-12);
    assert!((second.value() - 0.75).abs() < 1e-12);
    assert!(rest.iter().all(|v| v.value() == 0.0));
    assert_eq!(lane.finish()?.accepted().len(), 1);
    Ok(())
}

use std::time::Instant;

use li_factors::admission::{Model, admit};
use li_inference::finite::solve;

const SLOTS: usize = 8;
const WORK: usize = 70000;
const BUDGET: Budget = Budget {
    proposals: 8,
    labels: 257,
    cells: 4,
    tensor_bytes: 36,
};

fn sparse(rev: &str, size: usize) -> Result<Projection, Error> {
    let mut p = input(rev)?;
    for i in 2..size {
        p.observations.push(Occurrence {
            observation: pin(Kind::Observation, &format!("z{i}"), "1")?,
            aliases: BTreeMap::new(),
            gate: Gate::Complete,
            birth: false,
            noise: true,
        });
    }
    Ok(p)
}
fn private(p: &Projection, n: usize) -> Result<PrivateJournal, Error> {
    Ok(PrivateJournal::new(LocalJournal::new(
        p.generation.scope().clone(),
        n,
        256,
    )?))
}
fn provision<'a, G: Fence>(
    journal: &'a mut PrivateJournal,
    p: &Projection,
    pair: Pair,
    gate: G,
) -> Result<CollectiveLane<'a, G>, Failure> {
    CollectiveLane::start(
        p.clone(),
        BTreeMap::from([(ID, Box::new(pair) as Box<dyn FactorProvider>)]),
        journal,
        Limits {
            slots: SLOTS,
            admission: BUDGET,
            work: WORK,
        },
        gate,
    )
}
fn model(rev: &str) -> Result<Model, Error> {
    let pair = Pair::default();
    Ok(admit(
        sparse(rev, 256)?,
        &BTreeMap::from([(ID, &pair as &dyn FactorProvider)]),
        BUDGET,
        || true,
    )?)
}

#[test]
fn old_only_revocation_in_sparse_refresh_matches_cold() -> Result<(), Error> {
    let old = model("1")?;
    let new = model("2")?;
    let prior = solve(&old, WORK, || true)?;
    let cold = solve(&new, WORK, || true)?;
    assert_ne!(prior.components(), cold.components());
    for deny_after in [0, 1, 16, 128, 512] {
        let checks = std::cell::Cell::new(0);
        let fresh = prior.refresh(
            &new,
            WORK,
            |g| {
                if g == &new.projection().generation {
                    return true;
                }
                checks.set(checks.get() + 1);
                checks.get() <= deny_after
            },
            |_, _| true,
        )?;
        assert!(checks.get() > deny_after);
        assert_eq!(fresh.components(), cold.components());
    }
    Ok(())
}

#[test]
fn full_old_queue_and_revocation_leave_fifteen_views_identical()
-> Result<(), Error> {
    let p = scoped_input("tenant-1", "old", "2")?;
    let mut journal = private(&p, SLOTS)?;
    let gate = Revocable::default();
    let (tx, entered) = mpsc::sync_channel(1);
    let (resume, rx) = mpsc::sync_channel(1);
    let old = provision(
        &mut journal,
        &p,
        Pair {
            block: Some((tx, std::sync::Mutex::new(rx))),
            ..Pair::default()
        },
        gate.clone(),
    )?;
    let pending = (1..=8)
        .map(|key| Ok(old.submit_batch(batch(&p, key)?)?))
        .collect::<Result<Vec<_>, Error>>()?;
    entered.recv_timeout(WAIT)?;
    assert!(matches!(
        old.submit_batch(batch(&p, 9)?),
        Err(Failure::Capacity)
    ));
    let projections = (1..=15)
        .map(|i| scoped_input(&format!("tenant-{i}"), "current", "1"))
        .collect::<Result<Vec<_>, _>>()?;
    let mut journals = projections
        .iter()
        .map(|p| private(p, 2))
        .collect::<Result<Vec<_>, _>>()?;
    let lanes = journals
        .iter_mut()
        .zip(&projections)
        .map(|(j, p)| provision(j, p, Pair::default(), Private))
        .collect::<Result<Vec<_>, _>>()?;
    let mut transcripts = Vec::new();
    for key in [1, 2] {
        let ops = lanes
            .iter()
            .zip(&projections)
            .map(|(l, p)| Ok(l.submit_batch(batch(p, key)?)?))
            .collect::<Result<Vec<_>, Error>>()?;
        let answers = lanes
            .iter()
            .zip(ops)
            .map(|(l, op)| l.await_result(&op, WAIT))
            .collect::<Result<Vec<_>, _>>()?;
        assert!(answers.iter().all(|answer|matches!(answer.as_slice(),[a,b] if (a.value()-1.0).abs()<1e-12 && (b.value()-0.75).abs()<1e-12)));
        transcripts.push(answers);
        if key == 1 {
            *gate.0.lock().map_err(|_| Failure::Closed)? = true;
            resume.send(())?;
            for op in &pending {
                assert_eq!(old.await_result(op, WAIT), Err(Failure::Denied));
            }
        }
    }
    assert!(matches!(transcripts.as_slice(),[a,b] if a==b));
    assert_eq!(old.finish()?.accepted().len(), 1);
    for lane in lanes {
        assert_eq!(lane.finish()?.accepted().len(), 2);
    }
    Ok(())
}

use std::collections::VecDeque;

use li_runtime::sealed::Operation;

#[derive(Default)]
struct Samples {
    candidate: Vec<u128>,
    elapsed: Vec<u128>,
    max_gap: u128,
    drain: u128,
}

struct Measured<'owner> {
    projection: Projection,
    lane: CollectiveLane<'owner, Private>,
    entered: mpsc::Receiver<Instant>,
    pending: VecDeque<(Instant, Operation)>,
    previous: Option<Instant>,
    expected: Option<[u64; 2]>,
    key: u64,
}

impl Measured<'_> {
    fn offer(&mut self) -> Result<(), Error> {
        self.key += 1;
        let start = Instant::now();
        let op = self.lane.submit_batch(batch(&self.projection, self.key)?)?;
        self.pending.push_back((start, op));
        Ok(())
    }

    fn settle(&mut self, samples: &mut Samples) -> Result<(), Error> {
        let (start, op) =
            self.pending.pop_front().ok_or("missing operation")?;
        let result = self.lane.await_result(&op, WAIT)?;
        let end = Instant::now();
        let entered = self.entered.try_recv()?;
        samples
            .candidate
            .push(entered.duration_since(start).as_nanos());
        samples.elapsed.push(end.duration_since(start).as_nanos());
        if let Some(previous) = self.previous.replace(entered) {
            samples.max_gap = samples
                .max_gap
                .max(entered.duration_since(previous).as_nanos());
        }
        let [a, b] = result.as_slice() else {
            return Err("missing pair".into());
        };
        let expected = if self.projection.generation.bundle().revision() == "1"
        {
            0.75
        } else {
            0.25
        };
        assert!(
            (a.value() - 1.0).abs() < 1e-12 &&
                (b.value() - expected).abs() < 1e-12
        );
        let bits = [a.value().to_bits(), b.value().to_bits()];
        assert_eq!(*self.expected.get_or_insert(bits), bits);
        Ok(())
    }
}

fn waves(
    lanes: &mut [Measured<'_>],
    mode: &str,
    repetition: usize,
    count: usize,
) -> Result<Samples, Error> {
    let mut samples = Samples::default();
    let width = lanes.len();
    let mut visits = (0..width).collect::<Vec<_>>();
    visits.rotate_left(repetition % width);
    for _ in 0..count {
        for step in 0..width * SLOTS {
            let offset = if mode == "burst" {
                step / SLOTS
            } else {
                step % width
            };
            let index = *visits.get(offset).ok_or("invalid visit")?;
            let lane = lanes.get_mut(index).ok_or("missing lane")?;
            lane.offer()?;
            if mode == "serial" {
                lane.settle(&mut samples)?;
            }
        }
        if mode != "serial" {
            let start = Instant::now();
            for _ in 0..SLOTS {
                for &index in &visits {
                    lanes
                        .get_mut(index)
                        .ok_or("missing lane")?
                        .settle(&mut samples)?;
                }
            }
            samples.drain += start.elapsed().as_nanos();
        }
        visits.rotate_left(1);
    }
    assert_eq!(samples.elapsed.len(), width * count * SLOTS);
    Ok(samples)
}

fn percentiles(values: &mut [u128]) -> Result<String, Error> {
    values.sort_unstable();
    let mut columns = Vec::new();
    for p in [50, 95, 99] {
        let rank = (values.len() * p).div_ceil(100);
        columns.push(
            values
                .get(rank.checked_sub(1).ok_or("empty samples")?)
                .ok_or("missing percentile")?
                .to_string(),
        );
    }
    Ok(columns.join(","))
}

#[test]
fn measured_wave() -> Result<(), Error> {
    let raw = std::env::var("LI_D3_PANEL")
        .unwrap_or_else(|_| "round,2,1".to_owned());
    let fields = raw.split(',').collect::<Vec<_>>();
    let [mode, width, repetition] = fields.as_slice() else {
        return Err("invalid schedule".into());
    };
    let width = width.parse::<usize>()?;
    let repetition = repetition.parse::<usize>()?;
    assert!(
        matches!(*mode, "serial" | "burst" | "round") &&
            matches!(width, 1 | 2 | 16) &&
            (1..=5).contains(&repetition)
    );
    let setup = Instant::now();
    let projections = (0..width)
        .map(|i| {
            scoped_input(
                &format!("tenant-{i}"),
                "view",
                if i % 2 == 0 { "1" } else { "2" },
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let records = 68 * SLOTS;
    let mut journals = projections
        .iter()
        .map(|p| private(p, records))
        .collect::<Result<Vec<_>, _>>()?;
    let mut lanes = Vec::new();
    for (p, journal) in projections.into_iter().zip(&mut journals) {
        let (tx, entered) = mpsc::sync_channel(SLOTS);
        let lane = provision(
            journal,
            &p,
            Pair {
                first_candidate: Some(tx),
                ..Pair::default()
            },
            Private,
        )?;
        lanes.push(Measured {
            projection: p,
            lane,
            entered,
            pending: VecDeque::with_capacity(SLOTS),
            previous: None,
            expected: None,
            key: 0,
        });
    }
    let cold = setup.elapsed().as_nanos();
    let warmup = Instant::now();
    waves(&mut lanes, mode, repetition, 4)?;
    let warm = warmup.elapsed().as_nanos();
    for lane in &mut lanes {
        lane.previous = None;
    }
    let start = Instant::now();
    let mut data = waves(&mut lanes, mode, repetition, 64)?;
    let window = start.elapsed().as_nanos();
    let stop = Instant::now();
    for lane in lanes {
        assert_eq!(lane.lane.finish()?.accepted().len(), records);
    }
    let shutdown = stop.elapsed().as_nanos();
    println!(
        "LI_D3,{mode},{width},{repetition},{cold},{warm},{window},{},{shutdown},{},{},{},{},{}",
        data.drain,
        data.elapsed.len(),
        records * width,
        data.max_gap,
        percentiles(&mut data.candidate)?,
        percentiles(&mut data.elapsed)?
    );
    Ok(())
}
