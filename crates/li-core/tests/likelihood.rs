//! Small observation-space normalization and dependence oracles.
use li_core::likelihood::{Channel, EvidenceLaw, Observations};

#[test]
fn three_rows_share_one_latent_draw() -> Result<(), &'static str> {
    let mut total = 0.;
    let mut triple = 0.;
    let mut pair = 0.;
    for code in 0..8 {
        let c = Channel {
            levels: 2,
            redraw_ppm: vec![200_000, 400_000],
            values: (0..3).map(|i| Some((code >> i) & 1)).collect(),
        };
        let observed = Observations::new(vec![0, 0, 1], vec![c])?;
        let p = observed.log_likelihood(&[0, 0, 0])?.exp();
        total += p;
        if code == 0 {
            triple = p / 0.125;
            pair = observed.log_likelihood(&[0, 0, 1])?.exp() / 0.125;
            assert!(
                (p - (0.9 * 0.9 * 0.8 + 0.1 * 0.1 * 0.2) / 2.).abs() < 1e-12
            );
        }
    }
    assert!((total - 1.).abs() < 1e-12);
    assert!((pair - 1.64).abs() < 1e-12);
    assert!((triple - pair * 1.48 * 1.48).abs() > 0.5);
    Ok(())
}

#[test]
fn evidence_routes_cannot_claim_each_others_semantics()
-> Result<(), &'static str> {
    let c = Channel {
        levels: 2,
        redraw_ppm: vec![300_000],
        values: vec![Some(0), None],
    };
    let data = Observations::new(vec![0, 0], vec![c.clone()])?;
    assert_eq!(data.law(), EvidenceLaw::CategoricalRedrawV1);
    assert_eq!(data.log_likelihood(&[0, 0])?, data.log_likelihood(&[0, 1])?);
    assert!(data.log_likelihood(&[0]).is_err());
    assert!(Observations::new(vec![0, 1], vec![c.clone()]).is_err());
    assert!(
        Observations::new(
            vec![0, 0],
            vec![Channel {
                redraw_ppm: vec![0],
                ..c.clone()
            }]
        )
        .is_err()
    );
    assert!(
        Observations::new(
            vec![0, 0],
            vec![Channel {
                values: vec![Some(2), None],
                ..c
            }]
        )
        .is_err()
    );
    Ok(())
}
