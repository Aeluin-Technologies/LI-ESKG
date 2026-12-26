use li_core::scoped::{Issuer, Kind, Ref, ScopeError};

#[test]
fn occurrence_identity_includes_issuer_and_tenant() -> Result<(), ScopeError> {
    let observation = |tenant: &str, installation: &str| {
        Ref::new(
            tenant,
            Issuer::new("K", installation, "w", "docs")?,
            Kind::Observation,
            "7",
            "r",
        )
    };
    let original = observation("a", "first")?;
    assert_ne!(original, observation("a", "second")?);
    assert_ne!(original, observation("b", "first")?);
    for malformed in ["", " ", "a\0b", &"x".repeat(257)] {
        assert!(observation("a", malformed).is_err());
    }
    Ok(())
}
