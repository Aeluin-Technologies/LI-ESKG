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

#[test]
fn all_approval_fields_round_trip_independently() -> Result<(), ScopeError> {
    use li_core::scoped::{DefinitionFields, DefinitionPin};
    let issuer = Issuer::new("o", "i", "w", "c")?;
    let pin = DefinitionPin::new(DefinitionFields {
        source: Ref::new("t", issuer.clone(), Kind::Definition, "src", "1")?,
        namespace: "n",
        ontology: "ontology",
        version: "v",
        symbol_kind: "type",
        symbol_key: "s",
        generation: "g",
        deployment: "d",
        profile: "strict",
        archive: [3; 32],
        compiled: [5; 32],
        required: 17,
        evidence: Ref::new("t", issuer, Kind::Payload, "evidence", "2")?,
    })?;
    assert_eq!(DefinitionPin::new(pin.fields())?, pin);
    Ok(())
}
