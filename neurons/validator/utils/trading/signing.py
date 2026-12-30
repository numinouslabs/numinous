import hashlib
from collections.abc import Sequence
from datetime import datetime
from typing import NamedTuple
from uuid import UUID

_EXIT = hashlib.sha256(b"exit").digest()


class Vault(NamedTuple):
    chain_id: int
    address: str


def shares_hash(shares: Sequence[str] | None) -> bytes:
    if shares is None:
        return _EXIT
    return hashlib.sha256(",".join(shares).encode()).digest()


def trade_message(
    vault: Vault,
    market_id: UUID,
    seen_version: int,
    valid_until: datetime,
    shares: Sequence[str] | None,
    limit_units: int,
) -> bytes:
    return hashlib.sha256(
        b"numinous vault trade"
        + vault.chain_id.to_bytes(32, "big")
        + bytes.fromhex(vault.address.removeprefix("0x"))
        + market_id.bytes
        + seen_version.to_bytes(8, "big")
        + int(valid_until.timestamp()).to_bytes(8, "big")
        + shares_hash(shares)
        + limit_units.to_bytes(16, "big")
    ).digest()
