# src/rhosocial/llm_center/storage/kms.py

"""KMS-backed content keyring.

The cipher is synchronous, so the KMS is consulted once, eagerly, when the
provider is created: the active version plus every version still needed to
decrypt unexpired rows. Rotation means building a new provider with the new
active version; old versions stay in the ring until their rows expire.

The client is a narrow protocol -- a real KMS adapter implements two methods,
and tests use a fake. No key material is logged or stored.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from .content import VersionedKeyring


@runtime_checkable
class ContentKeyClient(Protocol):
    """The KMS capability the keyring needs."""

    async def active_version(self) -> str: ...

    async def key(self, version: str) -> bytes: ...


class KmsContentKeyProvider(VersionedKeyring):
    """A keyring whose material was fetched from a KMS client."""

    @classmethod
    async def create(
        cls,
        client: ContentKeyClient,
        versions: Sequence[str],
    ) -> KmsContentKeyProvider:
        """Fetch every needed version, including whatever is active now."""
        active = await client.active_version()
        wanted = list(dict.fromkeys([*versions, active]))
        keys = {version: await client.key(version) for version in wanted}
        return cls(keys, active)
