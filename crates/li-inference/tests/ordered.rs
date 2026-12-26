//! Enumerate all choices of predecessor independently of the recurrence.

use std::collections::BTreeMap;

use li_inference::finite::SolveError;
use li_inference::ordered::Law;

type Error = Box<dyn std::error::Error>;

#[test]
fn six_forests_induce_five_partitions() -> Result<(), Error> {
    let law = Law::new(vec![vec![], vec![2.0], vec![3.0, 4.0]])?;
    let masses = [
        ([0, 0, 0], 14.0 / 24.0),
        ([0, 0, 1], 2.0 / 24.0),
        ([0, 1, 0], 3.0 / 24.0),
        ([0, 1, 1], 4.0 / 24.0),
        ([0, 1, 2], 1.0 / 24.0),
    ];
    for (labels, p) in masses {
        assert!((law.log_mass(&labels)?.exp() - p).abs() < 1e-12);
    }
    assert_eq!(law.greedy()?, [0, 0, 0]);
    assert_eq!(law.log_mass(&[0, 2, 1]), Err(SolveError::Invalid));
    assert_eq!(law.log_mass(&[0, 1]), Err(SolveError::Invalid));
    assert_eq!(law.marginals(|| false), Err(SolveError::Cancelled));
    Ok(())
}

#[test]
fn exact_marginals_match_all_120_forests() -> Result<(), Error> {
    let rows = vec![
        vec![],
        vec![0.4],
        vec![3.0, 0.2],
        vec![1.0, 0.5, 2.0],
        vec![0.3, 1.0, 4.0, 0.1],
    ];
    let mut support = BTreeMap::from([(Vec::<usize>::new(), 1.0)]);
    for row in &rows {
        let mut next = BTreeMap::new();
        let denominator = 1.0 + row.iter().sum::<f64>();
        for (prefix, mass) in support {
            let new = prefix.iter().max().map_or(0, |k| k + 1);
            for (label, weight) in prefix
                .iter()
                .copied()
                .zip(row.iter().copied())
                .chain([(new, 1.0)])
            {
                let mut key = prefix.clone();
                key.push(label);
                *next.entry(key).or_insert(0.0) += mass * weight / denominator;
            }
        }
        support = next;
    }
    assert_eq!(support.len(), 52);
    let law = Law::new(rows)?;
    for (labels, p) in &support {
        assert!((law.log_mass(labels)?.exp() - p).abs() < 1e-12);
    }
    let probabilities = law.marginals(|| true)?;
    assert_eq!(probabilities.len(), 10);
    for (i, j, p) in probabilities {
        let expected = support
            .iter()
            .filter(|(labels, _)| labels.get(i) == labels.get(j))
            .map(|(_, mass)| mass)
            .sum::<f64>();
        assert!((p - expected).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn a_new_observation_retains_the_frozen_prefix_law() -> Result<(), Error> {
    let mut rows = vec![vec![], vec![3.0], vec![0.4, 0.02]];
    let first = Law::new(rows.clone())?.marginals(|| true)?;
    rows.push(vec![1.0, 2.0, 1000.0]);
    let second = Law::new(rows)?.marginals(|| true)?;
    assert!(second.starts_with(&first));
    for malformed in [
        vec![],
        vec![vec![1.0]],
        vec![vec![], vec![f64::NAN]],
        vec![vec![], vec![0.0]],
        vec![vec![]; 513],
    ] {
        assert!(Law::new(malformed).is_err());
    }
    Ok(())
}
