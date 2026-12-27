//! Private L1 experiment. No conversion to a persisted model or receipt.
use li_core::dependence::Projection;

pub use super::literal::Prefixes;
use super::{
    Fallible, Invalid, Law, Method, Request, Run, SolveError, check,
    infer_inner, literal, log_evidence, pairs, reserve,
};

/// Exactly one observation mechanism for the entire authorized roster.
pub enum Observation<'a> {
    /// Existing typed finite trajectory model.
    TrajectoryV2(&'a Projection),
    /// L1 entity-specific distributions on two literal prefixes.
    LiteralUrnV1(&'a [Prefixes], &'a [Prefixes]),
    /// L1 independent redraws from the same training base.
    LiteralRedrawV1(&'a [Prefixes], &'a [Prefixes]),
}

/// Private observations of one experiment. These include confidential data.
pub struct ResultSet {
    /// The ordinary distribution and summary.
    pub run: Run,
    /// Number of global mixture components.
    pub scenarios: usize,
    /// Restorable absolute row log mass.
    pub offset: f64,
    /// Normalized log probability for enumeration only.
    pub evidence: Option<f64>,
    /// Both tails, ordered by chain, retained sweep and monitor index.
    pub conditional: Vec<(f64, f64)>,
}

#[derive(Default)]
pub(super) struct Supplement<'a> {
    pub(super) rows: &'a [literal::Row],
    pub(super) monitor: &'a [usize],
    pub(super) conditional: Vec<(f64, f64)>,
    pub(super) extra_work: u64,
    pub(super) extra_bytes: u64,
}

fn resources(
    request: &Request<'_>,
    n: usize,
    training: usize,
    monitors: usize,
) -> Fallible<(u64, u64)> {
    let b = request.budget;
    if !(2..=8).contains(&b.chains) ||
        !(1..=4096).contains(&b.burn) ||
        !(2..=1024).contains(&b.draws) ||
        b.bytes > 536_870_912 ||
        b.work > 1_000_000_000_000 ||
        !(2..=864).contains(&n) ||
        (request.method == Method::Exact && n > 8) ||
        training > 4096
    {
        return Err(SolveError::Budget);
    }
    let draws = (b.chains * b.draws) as u64;
    let n = n as u64;
    let q = request.queries.len() as u64;
    let m = monitors as u64;
    let output = if request.method == Method::Exact {
        4140
    } else {
        draws
    };
    // Reserve trace doubles, codec copies and per-sweep scratch. The
    // independent JSON envelope also caps input and output buffers.
    let mut bytes =
        m * (128 * draws + 256) + 128 * q + output * (16 * n + 256);
    let mut work = (4 * m + 2 * q + n) * output;
    if training > 0 {
        let input = training as u64 + n;
        bytes += 4096 * input;
        work += 128 * input + 128 * n * output;
        if request.method == Method::Collapsed {
            work +=
                (b.chains * (b.draws + b.burn)) as u64 * n * (32 * n + 128);
        }
    }
    if bytes > b.bytes || work > b.work {
        return Err(SolveError::Budget);
    }
    Ok((work, bytes))
}

/// Run the prespecified study. The host must enforce independent folds
/// and protect all outputs. The ordinary solver has no monitoring route.
///
/// # Errors
/// Invalid inputs, inadequate budgets, cancellation and unsupported
/// floating-point ranges withhold the complete result.
pub fn run(
    observation: Observation<'_>,
    request: &Request<'_>,
    monitor: &[usize],
    live: impl Fn() -> bool,
) -> Fallible<ResultSet> {
    check(&live)?;
    let (n, training) = match observation {
        Observation::TrajectoryV2(p) => (p.observations.rows.len(), 0),
        Observation::LiteralUrnV1(t, r) |
        Observation::LiteralRedrawV1(t, r) => {
            if t.is_empty() {
                return Err(Invalid);
            }
            (r.len(), t.len())
        },
    };
    if !matches!(request.method, Method::Exact | Method::Collapsed) ||
        !request.selection.valid() ||
        !request.guides.is_empty() ||
        monitor.len() > 32 ||
        (!monitor.is_empty() && request.method != Method::Collapsed) ||
        monitor.windows(2).any(|p| p.first() >= p.last()) ||
        monitor.iter().any(|&i| i >= request.queries.len())
    {
        return Err(Invalid);
    }
    let (extra_work, extra_bytes) =
        resources(request, n, training, monitor.len())?;
    if !pairs(n, request.queries) {
        return Err(Invalid);
    }
    let (law, rows): (Law, Vec<literal::Row>) = match observation {
        Observation::TrajectoryV2(p) => {
            let compiled = p.compile_checked(&live);
            check(&live)?;
            (compiled.map_err(|_| Invalid)?, vec![])
        },
        Observation::LiteralUrnV1(t, r) => literal::compile(t, r, &live)?,
        Observation::LiteralRedrawV1(t, r) => {
            (literal::compile(t, r, &live)?.0, vec![])
        },
    };
    let (_, _, count) = reserve(&law, request)?;
    let mut supplement = Supplement {
        rows: &rows,
        monitor,
        extra_work,
        extra_bytes,
        conditional: Vec::new(),
    };
    let run = infer_inner(&law, request, &live, &mut supplement)?;
    if supplement.conditional.len() != count * monitor.len() {
        return Err(Invalid);
    }
    let evidence = (request.method == Method::Exact)
        .then(|| log_evidence(&law, request.selection, &run))
        .transpose()?;
    check(&live)?;
    Ok(ResultSet {
        run,
        conditional: supplement.conditional,
        scenarios: law.scenarios(),
        offset: law.total_offset(),
        evidence,
    })
}
