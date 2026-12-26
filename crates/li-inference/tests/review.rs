//! Decision rules over full joint laws, never independent edge promotion.
use li_inference::partitions::review::{Loss, review};
use li_inference::partitions::{Problem, Search, solve};
type Error = Box<dyn std::error::Error>;

#[test]
fn ambiguity_and_unsupported_links_survive_tie_breaks() -> Result<(), Error> {
    let law = solve(
        &Problem {
            size: 3,
            must_link: vec![(0, 1)],
            ..Problem::default()
        },
        Search::Exact { work: 500 },
        || true,
    )?;
    for loss in [Loss::Map, Loss::Binder, Loss::Variation, Loss::Correlation] {
        let decision = review(&law, loss, 1.0, &[(0, 2)])?;
        assert!(decision.recommendation.is_none());
        assert_eq!(decision.minima.len(), 2);
        assert_eq!(decision.forced, [(0, 1)]);
        assert_eq!(decision.optional, [(0, 2), (1, 2)]);
        assert_eq!(decision.unsupported, [(0, 1), (1, 2)]);
    }
    Ok(())
}

#[test]
fn risk_budget_and_inexact_law_cannot_recommend_a_partition()
-> Result<(), Error> {
    let problem = Problem {
        size: 3,
        pairs: vec![(0, 1, 1.0), (1, 2, 1.0)],
        ..Problem::default()
    };
    let law = solve(&problem, Search::Exact { work: 500 }, || true)?;
    assert!(review(&law, Loss::Map, 0.01, &[])?.recommendation.is_none());
    assert_eq!(review(&law, Loss::Map, 1.0, &[])?.recommendation, Some(0));
    assert_eq!(
        review(&law, Loss::Binder, 1.0, &[])?.minima,
        review(&law, Loss::Correlation, 1.0, &[])?.minima
    );
    let pruned = solve(
        &problem,
        Search::Beam {
            width: 1,
            work: 500,
            tolerance: 0.01,
        },
        || true,
    )?;
    assert!(review(&pruned, Loss::Map, 1.0, &[]).is_err());
    Ok(())
}
