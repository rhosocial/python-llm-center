# src/rhosocial/llm_center/storage/content.py

"""Governed content retention: keyring, AES-GCM cipher, redaction, repository.

Retention is off unless a deployment enables it. When enabled, request and/or
response payloads are redacted (optional), encrypted with a versioned key and
stored in their own table with a TTL. The metadata tables never see content and
the key material never enters the database.

The keyring is a protocol: the environment implementation ships now, a KMS
implementation plugs in later without touching the repository.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol, cast, runtime_checkable

from pydantic import BaseModel, ConfigDict, SecretBytes
from rhosocial.agentplane.errors import ServiceUnavailable

from ..contracts.content import ContentPolicy, ContentView
from ..contracts.models import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    InputPart,
    Message,
    ReasoningPart,
    TextPart,
    ToolCall,
)
from ..contracts.principal import PrincipalFilter, PrincipalKey
from .module import LlmStorageModule
from .records import AsyncContentAuditRecord, AsyncContentRecord
from .repositories import AsyncRepository

logger = logging.getLogger(__name__)

#: AES-256 needs exactly this many key bytes.
KEY_BYTES = 32
#: GCM standard nonce length.
NONCE_BYTES = 12


class ContentKey(BaseModel):
    """One versioned key; the material never appears in repr or dumps."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str
    secret: SecretBytes

    def material(self) -> bytes:
        return self.secret.get_secret_value()


@runtime_checkable
class ContentKeyProvider(Protocol):
    """The keyring the cipher reads: one active key, any version for decrypt."""

    def active_key(self) -> ContentKey: ...

    def key_for(self, version: str) -> ContentKey | None: ...


class VersionedKeyring:
    """A validated versioned keyring with synchronous reads after construction.

    The cipher is synchronous; a key source that is not (a KMS) must fetch
    eagerly in its factory and hand the material to this class.
    """

    def __init__(self, keys: Mapping[str, bytes], active_version: str) -> None:
        if not keys:
            raise ValueError("content retention needs at least one key")
        for version, material in keys.items():
            if not version:
                raise ValueError("content key versions cannot be empty")
            if len(material) != KEY_BYTES:
                raise ValueError(
                    f"content key {version!r} must be {KEY_BYTES} bytes, got {len(material)}"
                )
        if active_version not in keys:
            raise ValueError(f"active content key {active_version!r} is not in the keyring")
        self._keys = {
            version: ContentKey(version=version, secret=SecretBytes(material))
            for version, material in keys.items()
        }
        self._active = active_version

    def active_key(self) -> ContentKey:
        return self._keys[self._active]

    def key_for(self, version: str) -> ContentKey | None:
        return self._keys.get(version)


class EnvContentKeyProvider(VersionedKeyring):
    """A keyring parsed from ``version:base64key`` pairs in a secret string."""

    SEPARATOR = ","

    @classmethod
    def from_spec(cls, spec: str, active_version: str) -> EnvContentKeyProvider:
        """Parse ``v1:base64,v2:base64`` and select the active version."""
        keys: dict[str, bytes] = {}
        for entry in spec.split(cls.SEPARATOR):
            item = entry.strip()
            if not item:
                continue
            version, _, encoded = item.partition(":")
            if not version or not encoded:
                raise ValueError("content key entries are 'version:base64key'")
            try:
                keys[version] = base64.b64decode(encoded, validate=True)
            except ValueError as exc:
                raise ValueError(f"content key {version!r} is not valid base64") from exc
        return cls(keys, active_version)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> EnvContentKeyProvider:
        source = os.environ if env is None else env
        return cls.from_spec(
            source.get("LLM_CENTER_CONTENT_KEYS", ""),
            source.get("LLM_CENTER_CONTENT_ACTIVE_KEY", ""),
        )


class EncryptedPayload(BaseModel):
    """Ciphertext plus everything needed to decrypt and verify it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key_version: str
    nonce: bytes
    ciphertext: bytes
    content_sha256: str
    size_bytes: int


class ContentCipher:
    """AES-256-GCM over a versioned keyring."""

    def __init__(self, provider: ContentKeyProvider) -> None:
        self._provider = provider

    @property
    def provider(self) -> ContentKeyProvider:
        return self._provider

    @staticmethod
    def engine(key: bytes) -> Any:
        """The AEAD implementation; the extra is imported only when used."""
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise RuntimeError(
                "content retention requires the 'content' extra (cryptography)"
            ) from exc
        return AESGCM(key)

    def encrypt(self, plaintext: bytes, *, aad: str) -> EncryptedPayload:
        key = self._provider.active_key()
        nonce = os.urandom(NONCE_BYTES)
        ciphertext = self.engine(key.material()).encrypt(nonce, plaintext, aad.encode("utf-8"))
        return EncryptedPayload(
            key_version=key.version,
            nonce=nonce,
            ciphertext=ciphertext,
            content_sha256=hashlib.sha256(plaintext).hexdigest(),
            size_bytes=len(plaintext),
        )

    def decrypt(self, payload: EncryptedPayload, *, aad: str) -> bytes:
        key = self._provider.key_for(payload.key_version)
        if key is None:
            raise ServiceUnavailable(
                "stored content cannot be decrypted",
                details={"reason": "unknown_key_version"},
            )
        try:
            plaintext = cast(
                bytes,
                self.engine(key.material()).decrypt(
                    payload.nonce, payload.ciphertext, aad.encode("utf-8")
                ),
            )
        except Exception as exc:  # noqa: BLE001 - AEAD failures are one class
            raise ServiceUnavailable(
                "stored content cannot be decrypted",
                details={"reason": "invalid_ciphertext"},
            ) from exc
        if hashlib.sha256(plaintext).hexdigest() != payload.content_sha256:
            raise ServiceUnavailable(
                "stored content cannot be decrypted",
                details={"reason": "integrity_mismatch"},
            )
        return plaintext


class ContentRedactor:
    """Best-effort regex redaction applied before encryption; empty by default."""

    REPLACEMENT = "[redacted]"

    def __init__(self, patterns: Sequence[str] = ()) -> None:
        self._patterns = tuple(re.compile(pattern) for pattern in patterns)

    @property
    def enabled(self) -> bool:
        return bool(self._patterns)

    def text(self, value: str) -> str:
        result = value
        for pattern in self._patterns:
            result = pattern.sub(self.REPLACEMENT, result)
        return result

    def value(self, value: Any) -> Any:
        """Redact every string inside a JSON-like value."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, Mapping):
            return {key: self.value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.value(item) for item in value)
        return value

    def message(self, message: Message) -> Message:
        """Redact text parts; media parts are kept verbatim for the encrypted store.

        Media redaction and media-specific retention are a later slice; in this
        one a media payload simply counts against the existing size ceiling.
        """
        parts: list[InputPart] = []
        for part in message.content:
            if isinstance(part, TextPart):
                parts.append(TextPart(text=self.text(part.text)))
            else:
                parts.append(part)
        return message.model_copy(
            update={
                "content": tuple(parts),
                "tool_calls": tuple(self.tool_call(call) for call in message.tool_calls),
                "reasoning": tuple(self.reasoning(part) for part in message.reasoning),
            }
        )

    def tool_call(self, call: ToolCall) -> ToolCall:
        return call.model_copy(update={"arguments": self.value(dict(call.arguments))})

    def reasoning(self, part: ReasoningPart) -> ReasoningPart:
        """Redact reasoning text; the signature and provider data stay verbatim.

        Those two fields are opaque provider state, not human-readable content,
        and are needed unchanged for the next turn to be accepted upstream.
        """
        return part.model_copy(update={"text": self.text(part.text)})

    def assistant(self, message: AssistantMessage) -> AssistantMessage:
        return message.model_copy(
            update={
                "content": tuple(TextPart(text=self.text(part.text)) for part in message.content),
                "tool_calls": tuple(self.tool_call(call) for call in message.tool_calls),
                "reasoning": tuple(self.reasoning(part) for part in message.reasoning),
            }
        )

    def request(self, request: ChatRequest) -> ChatRequest:
        if not self.enabled:
            return request
        return request.model_copy(
            update={"messages": tuple(self.message(message) for message in request.messages)}
        )

    def response(self, response: ChatResponse) -> ChatResponse:
        if not self.enabled:
            return response
        return response.model_copy(update={"message": self.assistant(response.message)})


class AsyncContentRepository(AsyncRepository):
    """Store, read and purge encrypted content under its retention policy."""

    REQUEST_KIND = "request"
    RESPONSE_KIND = "response"

    def __init__(
        self,
        storage: LlmStorageModule,
        cipher: ContentCipher,
        policy: ContentPolicy,
        redactor: ContentRedactor | None = None,
    ) -> None:
        super().__init__(storage)
        self._cipher = cipher
        self._policy = policy
        self._redactor = redactor or ContentRedactor(policy.redact_patterns)

    @property
    def policy(self) -> ContentPolicy:
        return self._policy

    @property
    def cipher(self) -> ContentCipher:
        return self._cipher

    @property
    def redactor(self) -> ContentRedactor:
        return self._redactor

    def is_expired(self, value: datetime | None, moment: datetime) -> bool:
        """Whether a stored expiry has passed (``None`` means no expiry)."""
        expires = self.as_utc(value)
        return expires is not None and expires <= moment

    @staticmethod
    def aad(request_id: int, kind: str, principal: PrincipalKey) -> str:
        """Bind ciphertext to its row, kind and owner."""
        return f"{request_id}:{kind}:{principal.issuer}:{principal.subject}"

    async def store(
        self,
        request_id: int,
        principal: PrincipalKey,
        *,
        request: ChatRequest | None = None,
        response: ChatResponse | None = None,
        trace_id: str = "",
        client_id: str = "",
    ) -> tuple[str, ...]:
        """Persist the kept payloads; returns the kinds written.

        A failure here is the caller's to log: retention is auxiliary and must
        not turn a served response into an error. Oversized payloads are
        refused and reported without content.
        """
        if not self._policy.enabled:
            return ()
        payloads: list[tuple[str, str]] = []
        if request is not None and self._policy.keeps_request:
            payloads.append((self.REQUEST_KIND, self.redactor.request(request).model_dump_json()))
        if response is not None and self._policy.keeps_response:
            payloads.append(
                (self.RESPONSE_KIND, self.redactor.response(response).model_dump_json())
            )
        written: list[str] = []
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=self._policy.ttl_seconds)
        for kind, serialized in payloads:
            encoded = serialized.encode("utf-8")
            if len(encoded) > self._policy.max_bytes:
                logger.warning(
                    "content payload over the size limit; request_id=%s kind=%s size=%s limit=%s",
                    request_id,
                    kind,
                    len(encoded),
                    self._policy.max_bytes,
                )
                continue
            encrypted = self._cipher.encrypt(
                encoded,
                aad=self.aad(request_id, kind, principal),
            )
            await self.upsert(
                request_id,
                principal,
                kind,
                encrypted,
                trace_id=trace_id,
                client_id=client_id,
                expires_at=expires_at,
            )
            written.append(kind)
        return tuple(written)

    async def upsert(
        self,
        request_id: int,
        principal: PrincipalKey,
        kind: str,
        encrypted: EncryptedPayload,
        *,
        trace_id: str,
        client_id: str,
        expires_at: datetime,
    ) -> None:
        async with self._storage.connection():
            async with AsyncContentRecord.transaction():
                query = (
                    AsyncContentRecord.query()
                    .where(AsyncContentRecord.c.request_id == request_id)
                    .where(AsyncContentRecord.c.content_kind == kind)
                )
                record = await self.locked(query).one()
                if record is None:
                    record = AsyncContentRecord(
                        id=str(uuid.uuid4()),
                        request_id=request_id,
                        content_kind=kind,
                        created_at=datetime.now(timezone.utc),
                    )
                record.principal_issuer = principal.issuer
                record.principal_subject = principal.subject
                record.principal_type = principal.principal_type
                record.principal_client_id = client_id
                record.trace_id = trace_id
                record.key_version = encrypted.key_version
                record.nonce = encrypted.nonce
                record.ciphertext = encrypted.ciphertext
                record.content_sha256 = encrypted.content_sha256
                record.size_bytes = encrypted.size_bytes
                record.expires_at = expires_at.replace(tzinfo=None)
                await record.save()

    async def owner_of(self, request_id: int) -> PrincipalKey | None:
        """The principal owning a request's content, without decrypting it."""
        try:
            async with self._storage.connection():
                row = (
                    await AsyncContentRecord.query()
                    .where(AsyncContentRecord.c.request_id == request_id)
                    .one()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("content storage unavailable", exc) from exc
        if row is None:
            return None
        if self.is_expired(row.expires_at, datetime.now(timezone.utc)):
            return None
        return PrincipalKey(
            issuer=row.principal_issuer,
            subject=row.principal_subject,
            principal_type=row.principal_type,
            client_id=row.principal_client_id,
        )

    async def load(
        self,
        request_id: int,
        principal: PrincipalKey,
        *,
        cross_principal: bool = False,
        principal_filter: PrincipalFilter | None = None,
    ) -> ContentView | None:
        """Decrypt one request's kept payloads for its owner (or an admin).

        Expired rows are invisible. A decryption failure is
        ``service_unavailable``: the caller must never mistake it for "absent"
        and re-run the provider call. ``filter`` optionally narrows the row by
        its stored principal columns (the indexed ones), so a read can never
        return content of a principal other than the one asked for.
        """
        try:
            async with self._storage.connection():
                query = AsyncContentRecord.query().where(
                    AsyncContentRecord.c.request_id == request_id
                )
                if principal_filter is not None and not principal_filter.is_empty:
                    if principal_filter.issuer is not None:
                        query = query.where(
                            AsyncContentRecord.c.principal_issuer == principal_filter.issuer
                        )
                    if principal_filter.subject is not None:
                        query = query.where(
                            AsyncContentRecord.c.principal_subject == principal_filter.subject
                        )
                if not cross_principal:
                    query = (
                        query.where(AsyncContentRecord.c.principal_issuer == principal.issuer)
                        .where(AsyncContentRecord.c.principal_subject == principal.subject)
                        .where(AsyncContentRecord.c.principal_type == principal.principal_type)
                    )
                rows = await query.order_by(AsyncContentRecord.c.content_kind).all()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("content storage unavailable", exc) from exc
        if not rows:
            return None
        now = datetime.now(timezone.utc)
        live = [row for row in rows if not self.is_expired(row.expires_at, now)]
        if not live:
            return None
        owner = PrincipalKey(
            issuer=live[0].principal_issuer,
            subject=live[0].principal_subject,
            principal_type=live[0].principal_type,
        )
        view = ContentView(
            request_id=request_id,
            principal=owner,
            expires_at=self.as_utc(live[0].expires_at),
        )
        request: ChatRequest | None = None
        response: ChatResponse | None = None
        for row in live:
            plaintext = self._cipher.decrypt(
                EncryptedPayload(
                    key_version=row.key_version,
                    nonce=row.nonce,
                    ciphertext=row.ciphertext,
                    content_sha256=row.content_sha256,
                    size_bytes=row.size_bytes,
                ),
                aad=self.aad(request_id, row.content_kind, owner),
            )
            if row.content_kind == self.REQUEST_KIND:
                request = ChatRequest.model_validate_json(plaintext)
            elif row.content_kind == self.RESPONSE_KIND:
                response = ChatResponse.model_validate_json(plaintext)
        return view.model_copy(update={"request": request, "response": response})

    async def load_response(
        self,
        request_id: int,
        principal: PrincipalKey,
    ) -> ChatResponse | None:
        """The stored response for replay, or ``None`` when absent/expired.

        Every replay attempt is audited. An audit failure is fail-closed: the
        caller gets ``service_unavailable`` instead of unaudited content.
        """
        view = await self.load(request_id, principal)
        if view is None:
            await self.audit(principal, action="replay", request_id=request_id, outcome="missing")
            return None
        await self.audit(principal, action="replay", request_id=request_id, outcome="ok")
        return view.response

    async def purge(self, *, now: datetime | None = None) -> int:
        """Delete expired rows; the audit entry carries a count, never content."""
        moment = now or datetime.now(timezone.utc)
        try:
            async with self._storage.connection():
                rows = await AsyncContentRecord.query().all()
                expired = [row for row in rows if self.is_expired(row.expires_at, moment)]
                for row in expired:
                    await row.delete()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("content storage unavailable", exc) from exc
        if expired:
            await self.audit(
                PrincipalKey(issuer="system", subject="purge"),
                action="purge",
                request_id=0,
                outcome=f"deleted:{len(expired)}",
            )
        return len(expired)

    async def audit(
        self,
        actor: PrincipalKey,
        *,
        action: str,
        request_id: int,
        outcome: str,
    ) -> None:
        """Record a read/purge event; failure is fail-closed for content reads."""
        try:
            async with self._storage.connection():
                await AsyncContentAuditRecord(
                    actor_issuer=actor.issuer,
                    actor_subject=actor.subject,
                    actor_type=actor.principal_type,
                    action=action,
                    request_id=request_id,
                    outcome=outcome,
                    created_at=datetime.now(timezone.utc).replace(tzinfo=None),
                ).save()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable("content audit storage unavailable", exc) from exc

    async def audit_entries(self) -> list[AsyncContentAuditRecord]:
        """Every audit row, oldest first -- tests and operator inspection."""
        async with self._storage.connection():
            return list(
                await AsyncContentAuditRecord.query().order_by(AsyncContentAuditRecord.c.id).all()
            )
