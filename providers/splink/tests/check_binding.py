"""Type-check the accepted projection against the repository's licorne.pyi."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from licorne import Observation, ProviderContext

    from li_splink import Record, Scope

    def project(
        pin: bytes, context: ProviderContext, observation: Observation
    ) -> tuple[Scope, Record]:
        return Scope.capture(pin, context), Record(observation, None, None)
