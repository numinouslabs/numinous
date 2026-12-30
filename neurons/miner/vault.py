import hashlib
import time
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import NamedTuple

from bittensor.evm import (
    EvmRpc,
    EvmRpcError,
    EvmTxPreview,
    decode_result,
    encode_call,
    get_precompile,
    h160_to_ss58,
    prepare_transaction,
    send_transaction,
    ss58_to_pubkey,
)
from bittensor_wallet import Keypair
from eth_account.signers.local import LocalAccount
from eth_utils import keccak

from neurons.miner.vaults import ListedVault
from neurons.validator.utils.trading.units import UNITS_PER_ALPHA

NOBODY = "0x" + "00" * 20
COMPLETES_ANYWAY_AFTER = timedelta(days=7)
EXPIRES_AFTER = timedelta(days=14)
# the node names the price, and a transaction usually costs about 0.002 TAO
LARGEST_FEE_WEI = 5 * 10**16
LOOKS_AT_WHAT_ARRIVED = 5
SECONDS_BETWEEN_LOOKS = 3

_REFUSALS = {
    "AboveTheFreeBalance": "that is more than the free balance",
    "AboveTheHoldingLimit": "the vault cannot hold that much more",
    "AlreadyLinked": "this hotkey is already linked to a wallet",
    "BelowTheMinimum": "that is below the smallest withdrawal",
    "IsPaused": "the vault is paused",
    "NotTheWallet": "this hotkey is linked to another wallet, or to none yet: numi vault link",
    "NothingFree": "there is nothing free to withdraw",
    "WithdrawalNotReady": "the withdrawal is not ready yet",
}
_REFUSAL_OF = {"0x" + keccak(text=f"{name}()")[:4].hex(): why for name, why in _REFUSALS.items()}


class VaultRefused(Exception):
    pass


class NotEnoughAlpha(Exception):
    pass


class Unconfirmed(Exception):
    pass


class WithdrawalState(StrEnum):
    NONE = "none"
    WAITING = "waiting"
    READY = "ready"
    EXPIRED = "expired"


class Withdrawal(NamedTuple):
    state: WithdrawalState
    units: int
    ready_at: datetime | None
    expires_at: datetime | None


class Account(NamedTuple):
    wallet: str | None
    free_units: int
    locked_units: int
    withdrawal: Withdrawal


def _function(name: str, takes: tuple[str, ...], returns: tuple[str, ...] = ()) -> dict:
    return {
        "type": "function",
        "name": name,
        "inputs": [{"name": f"input_{place}", "type": kind} for place, kind in enumerate(takes)],
        "outputs": [
            {"name": f"output_{place}", "type": kind} for place, kind in enumerate(returns)
        ],
    }


_WALLET_OF = _function("walletOf", ("bytes32",), ("address",))
_FREE = _function("free", ("bytes32",), ("uint256",))
_LOCKED = _function("locked", ("bytes32",), ("uint256",))
_WITHDRAWAL_OF = _function("withdrawalOf", ("bytes32",), ("uint128", "uint64", "uint64"))
_LOCKS_POSTED_UNTIL = _function("locksPostedUntil", (), ("uint64",))
_VAULT_HOTKEY = _function("vaultHotkey", (), ("bytes32",))
_PAUSED = _function("paused", (), ("bool",))
_LINK = _function("link", ("bytes32", "bytes32", "bytes32"))
_DEPOSIT = _function("deposit", ("bytes32", "uint256"))
_REQUEST_WITHDRAWAL = _function("requestWithdrawal", ("bytes32", "uint128"))
_CANCEL_WITHDRAWAL = _function("cancelWithdrawal", ("bytes32",))
_WITHDRAW = _function("withdraw", ("bytes32",))


def _moment(timestamp: int) -> datetime:
    return datetime.fromtimestamp(timestamp, timezone.utc)


def link_message(chain_id: int, vault_address: str, hotkey: Keypair, wallet: str) -> bytes:
    return hashlib.sha256(
        b"numinous vault link"
        + chain_id.to_bytes(32, "big")
        + bytes.fromhex(vault_address.removeprefix("0x"))
        + bytes(hotkey.public_key)
        + bytes.fromhex(wallet.removeprefix("0x"))
    ).digest()


class VaultClient:
    def __init__(
        self, rpc: EvmRpc, chain_id: int, netuid: int, vault: ListedVault, hotkey: Keypair
    ) -> None:
        self.address = vault.address
        self._vault_key = ss58_to_pubkey(vault.hotkey)
        self.hotkey = hotkey.ss58_address
        self._rpc = rpc
        self._chain_id = chain_id
        self._netuid = netuid
        self._hotkey = hotkey
        self._key = "0x" + bytes(hotkey.public_key).hex()
        self._staking = get_precompile("staking-v2")

    def account(self) -> Account:
        wallet = self._read(_WALLET_OF, self._key)
        return Account(
            None if wallet == NOBODY else wallet,
            self._read(_FREE, self._key),
            self._read(_LOCKED, self._key),
            self._withdrawal(),
        )

    def _withdrawal(self) -> Withdrawal:
        units, requested, ready = self._read_all(_WITHDRAWAL_OF, self._key)
        if units == 0:
            return Withdrawal(WithdrawalState.NONE, 0, None, None)

        now = _moment(
            int(self._rpc.call("eth_getBlockByNumber", ["latest", False])["timestamp"], 16)
        )
        requested_at, expires_at = _moment(requested), _moment(requested) + EXPIRES_AFTER
        locks_posted_since = self._read(_LOCKS_POSTED_UNTIL) > requested
        if now > expires_at:
            state = WithdrawalState.EXPIRED
        elif (locks_posted_since and now >= _moment(ready)) or (
            now >= requested_at + COMPLETES_ANYWAY_AFTER
        ):
            state = WithdrawalState.READY
        else:
            state = WithdrawalState.WAITING
        return Withdrawal(state, units, _moment(ready), expires_at)

    def link(self, wallet: LocalAccount) -> str:
        message = link_message(self._chain_id, self.address, self._hotkey, wallet.address)
        signature = self._hotkey.sign(message)
        halves = ("0x" + signature[:32].hex(), "0x" + signature[32:].hex())
        return self._send(wallet, self.address, _LINK, self._key, *halves)

    def deposit(self, wallet: LocalAccount, units: int) -> list[str]:
        if self._read(_WALLET_OF, self._key) != wallet.address.lower():
            raise VaultRefused(f"deposit: {_REFUSALS['NotTheWallet']}")
        if self._read(_PAUSED):
            raise VaultRefused(f"deposit: {_REFUSALS['IsPaused']}")
        if self._read(_VAULT_HOTKEY) != self._vault_key:
            raise VaultRefused("deposit: the vault answers with another hotkey than the listed one")

        ready = self._staked(wallet.address, self._vault_key)
        sent = []
        if ready < units:
            on_the_hotkey = self._staked(wallet.address, self._key)
            if ready + on_the_hotkey < units:
                raise NotEnoughAlpha(
                    f"the wallet holds {(ready + on_the_hotkey) / UNITS_PER_ALPHA} alpha staked on "
                    f"this hotkey; send it more with: btcli stake transfer "
                    f"--dest {h160_to_ss58(wallet.address)} --origin-netuid {self._netuid} "
                    f"--dest-netuid {self._netuid} --amount <alpha>"
                )
            sent.append(self._move(wallet, self._key, self._vault_key, units - ready))
            units = ready + self.arrived(wallet.address, self._vault_key, ready, units - ready)
        approve = self._staking.function("approve")
        sent.append(
            self._send(wallet, self._staking.address, approve, self.address, self._netuid, units)
        )
        sent.append(self._send(wallet, self.address, _DEPOSIT, self._key, units))
        return sent

    def request_withdrawal(self, wallet: LocalAccount, units: int) -> str:
        return self._send(wallet, self.address, _REQUEST_WITHDRAWAL, self._key, units)

    def cancel_withdrawal(self, wallet: LocalAccount) -> str:
        return self._send(wallet, self.address, _CANCEL_WITHDRAWAL, self._key)

    def withdrawn_units(self, wallet_address: str) -> int:
        return self._staked(wallet_address, self._vault_key)

    def units_in_the_key(self, wallet_address: str) -> int:
        return self._staked(wallet_address, self._key)

    def withdraw_to_the_key(self, wallet: LocalAccount, units: int) -> tuple[str, int]:
        before = self.withdrawn_units(wallet.address)
        transaction = self._send(wallet, self.address, _WITHDRAW, self._key)
        return transaction, self.arrived(wallet.address, self._vault_key, before, units)

    def send_home(self, wallet: LocalAccount, coldkey: str, units: int) -> list[str]:
        before = self.units_in_the_key(wallet.address)
        moved = self._move(wallet, self._vault_key, self._key, units)
        arrived = self.arrived(wallet.address, self._key, before, units)
        return [moved, self.sweep(wallet, coldkey, arrived)]

    def arrived(self, wallet_address: str, hotkey: str, before: int, expected: int) -> int:
        # the node can lag behind the move, and the chain can lose a unit in it
        for _ in range(LOOKS_AT_WHAT_ARRIVED):
            arrived = self._staked(wallet_address, hotkey) - before
            if arrived > 0:
                return min(arrived, expected)
            time.sleep(SECONDS_BETWEEN_LOOKS)
        raise Unconfirmed(
            "the alpha was moved and is not seen yet: look at numi vault status, it says how to "
            "finish"
        )

    def sweep(self, wallet: LocalAccount, coldkey: str, units: int) -> str:
        transfer = self._staking.function("transferStake")
        home = (ss58_to_pubkey(coldkey), self._key, self._netuid, self._netuid, units)
        return self._send(wallet, self._staking.address, transfer, *home)

    def _move(self, wallet: LocalAccount, origin: str, destination: str, units: int) -> str:
        move = self._staking.function("moveStake")
        between = (origin, destination, self._netuid, self._netuid, units)
        return self._send(wallet, self._staking.address, move, *between)

    def _staked(self, wallet_address: str, hotkey: str) -> int:
        coldkey = ss58_to_pubkey(h160_to_ss58(wallet_address))
        get_stake = self._staking.function("getStake")
        return self._read(get_stake, hotkey, coldkey, self._netuid, of=self._staking.address)

    def _read(self, function: dict, *values: object, of: str | None = None) -> object:
        return self._read_all(function, *values, of=of)[0]

    def _read_all(self, function: dict, *values: object, of: str | None = None) -> list:
        data = encode_call(function, list(values))
        return decode_result(function, self._rpc.eth_call({"to": of or self.address, "data": data}))

    def _send(self, wallet: LocalAccount, to: str, function: dict, *values: object) -> str:
        try:
            ready = prepare_transaction(
                self._rpc, wallet.address, to, data=encode_call(function, list(values))
            )
        except EvmRpcError as refused:
            why = _REFUSAL_OF.get(str(refused.data), str(refused))
            raise VaultRefused(f"{function['name']}: {why}") from None
        ready.gas = ready.gas * 6 // 5
        if ready.chain_id != self._chain_id:
            raise VaultRefused(f"the node is of chain {ready.chain_id}, not {self._chain_id}")
        if ready.gas * ready.gas_price_wei > LARGEST_FEE_WEI:
            raise VaultRefused(
                f"{function['name']}: the node asks for a fee of {ready.max_fee}, far above the usual"
            )
        return self._confirmed(function["name"], wallet, ready)

    def _confirmed(self, name: str, wallet: LocalAccount, ready: EvmTxPreview) -> str:
        transaction = "with no hash"
        try:
            transaction = send_transaction(self._rpc, wallet, ready, wait=False)["tx_hash"]
            receipt = self._rpc.wait_for_receipt(transaction)
        except (OSError, EvmRpcError) as error:
            raise Unconfirmed(
                f"{name} was sent ({transaction}) and may have gone through: look at numi vault "
                f"status before running it again ({error})"
            ) from None
        if receipt.get("status") != "0x1":
            raise VaultRefused(f"{name} failed on the chain: {transaction}")
        return transaction
