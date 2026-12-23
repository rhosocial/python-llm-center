# src/rhosocial/llm_center/storage/media.py

"""The simplest durable media store: files under one configured directory.

There is no object storage, CDN or backup here: a media payload is one file
named by a server-generated key, and the attachment row is its only index. The
key is two hex shards plus a random token, never a user filename, and it is
validated against a closed pattern before it touches the filesystem -- a key
carrying ``..`` or an absolute path can neither be stored nor read. Deleting a
file is the whole cleanup; an orphaned file is harmless and may be removed by
hand.

The filesystem API is synchronous, so the async twin wraps each operation in a
worker thread instead of blocking the event loop; it delegates to the sync
class and documents that asymmetry here, as the project rules require.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import uuid
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class StoredMedia(BaseModel):
    """What one saved payload occupies: its key, digest and size."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str = Field(min_length=1, max_length=100)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    byte_size: int = Field(ge=0)


class LocalMediaStore:
    """Media files under one directory, addressed by server-generated keys."""

    #: A key is one two-hex shard and a 30-hex token.
    KEY_PATTERN = re.compile(r"^[0-9a-f]{2}/[0-9a-f]{30}$")
    #: Leading characters of the token used as the directory shard.
    SHARD_CHARS = 2

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        """The directory every media file lives under."""
        return self._root

    @classmethod
    def new_key(cls) -> str:
        """One fresh server-generated key (a shard and a random token)."""
        token = uuid.uuid4().hex
        return f"{token[: cls.SHARD_CHARS]}/{token[cls.SHARD_CHARS:]}"

    def path_for(self, key: str) -> Path:
        """The file of *key*; refuses anything that is not a generated key."""
        if not self.KEY_PATTERN.fullmatch(key):
            raise ValueError("media key is not a server-generated key")
        return self._root / key

    def save(self, payload: bytes) -> StoredMedia:
        """Write one payload under a fresh key and return its facts."""
        key = self.new_key()
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.part")
        temporary.write_bytes(payload)
        temporary.replace(path)
        return StoredMedia(
            key=key,
            sha256=hashlib.sha256(payload).hexdigest(),
            byte_size=len(payload),
        )

    def read(self, key: str) -> bytes | None:
        """The payload of *key*, or ``None`` when the file is gone or invalid."""
        try:
            path = self.path_for(key)
        except ValueError:
            return None
        try:
            return path.read_bytes()
        except FileNotFoundError:
            return None

    def exists(self, key: str) -> bool:
        """Whether the file of *key* is present."""
        try:
            return self.path_for(key).is_file()
        except ValueError:
            return False

    def delete(self, key: str) -> bool:
        """Delete one file; whether it existed. Never raises for a bad key."""
        try:
            path = self.path_for(key)
        except ValueError:
            return False
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False


class AsyncLocalMediaStore:
    """The async twin of :class:`LocalMediaStore`: same methods, off the loop.

    The filesystem has no async API, so each method delegates the same
    operation to the sync store in a worker thread. There is no behavior of its
    own, which is exactly the point: both tracks share one implementation.
    """

    def __init__(self, store: LocalMediaStore) -> None:
        self._store = store

    @property
    def store(self) -> LocalMediaStore:
        """The synchronous store this twin wraps."""
        return self._store

    @property
    def root(self) -> Path:
        return self._store.root

    async def save(self, payload: bytes) -> StoredMedia:
        return await asyncio.to_thread(self._store.save, payload)

    async def read(self, key: str) -> bytes | None:
        return await asyncio.to_thread(self._store.read, key)

    async def exists(self, key: str) -> bool:
        return await asyncio.to_thread(self._store.exists, key)

    async def delete(self, key: str) -> bool:
        return await asyncio.to_thread(self._store.delete, key)
