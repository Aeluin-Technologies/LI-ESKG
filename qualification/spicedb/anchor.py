"""Two outcome-blind synthetic projections for a closed identity study."""

from hashlib import sha256

from li_splink import Field, FuzzyCalibration, Reference, Scope
from li_splink.bridge import Definition, Plan

DIGESTS = {
    1: "f0b0507cdb295f90bcbdc42bbbe1966b9fa9aa29fef229d0bb8594a53c9c3793",
    2: "6f3a178293ba802292f1162ae06881f3cfdc39fb48dcc861a98c50d297b89ec3",
}


def anchor(*, corrected: bool) -> Plan:
    """Pin the ordered inputs, actual GOL fixtures and only one exclusion."""
    names = ("arden", "stone", "stone" if corrected else "arden")
    roster = tuple(
        Reference(i, 2, sha256(f"{i}/{name}/110".encode()).digest())
        for i, name in enumerate(names, 1)
    )
    snapshot = 2 if corrected else 1
    return Plan(
        tenant="tenantA",
        issuer=("li", "node", "view", "study"),
        view="view",
        epoch="1",
        scope=Scope(
            sha256(b"".join(r.content_hash for r in roster)).digest(),
            snapshot,
            snapshot,
        ),
        definition=Definition(
            "1",
            "1",
            "qualification",
            "b92f356627cdaaf876e2fe97d7fcd33d9363583031cffbc433fae323679203f6",
            "3d920cab87ca3aaeda769b72fbd654484bf8326b5e93772c26755c4882079b22",
            "shape-review",
        ),
        operation="correction" if corrected else "first",
        question="anchor",
        previous="first" if corrected else None,
        valid=(10, 70),
        roster=roster,
        cannot_link=((0, 1),),
        model=FuzzyCalibration(
            11,
            12,
            13,
            0.02,
            Field(0.7, 0.01),
            Field(0.8, 0.04),
            name_near=Field(0.2, 0.03),
            population="synthetic-anchor",
        ),
        refutation="Verify the registration against original records.",
    )
