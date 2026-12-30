import functools
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import click
import httpx
from bittensor.evm import EvmRpc, EvmRpcError, evm_network
from bittensor_wallet import Keypair
from eth_account.signers.local import LocalAccount
from pydantic import JsonValue

from neurons.miner.client import BACKENDS, BackendRejected, MinerClient, MinerEnv
from neurons.miner.commands.common import (
    Alpha,
    ExitCode,
    emit,
    fail,
    naming_failures,
    wallet_options,
)
from neurons.miner.trading import in_alpha, written_alpha
from neurons.miner.vault import Account, VaultClient, Withdrawal, WithdrawalState
from neurons.miner.vaults import VAULTS, ListedVault, listed_vault
from neurons.miner.wallet import (
    DEFAULT_WALLET_PATH,
    EvmKeyUnavailable,
    evm_address,
    load_coldkey_address,
    load_hotkey,
    unlock_evm_wallet,
)


class _Miner(NamedTuple):
    env: MinerEnv
    hotkey: Keypair
    hotkey_name: str
    wallet_name: str
    wallet_path: Path
    evm_key: str

    def vault(self, listed: ListedVault) -> VaultClient:
        backend = BACKENDS[self.env]
        node = evm_network(backend.network)
        return VaultClient(EvmRpc(node.rpc_url), node.chain_id, backend.netuid, listed, self.hotkey)

    def evm_address(self) -> str:
        return evm_address(self.evm_key, self.wallet_name, self.wallet_path)

    def options(self) -> str:
        path = (
            "" if self.wallet_path == DEFAULT_WALLET_PATH else f" --wallet-path {self.wallet_path}"
        )
        key = "" if self.evm_key == "default" else f" --evm-key {self.evm_key}"
        return (
            f"--env {self.env} --wallet {self.wallet_name} --hotkey {self.hotkey_name}{path}{key}"
        )

    def withdraw_from(self, listed: ListedVault) -> str:
        return f"numi vault withdraw {self.options()} --vault {listed.address}"

    def unlock(self) -> LocalAccount:
        return unlock_evm_wallet(self.evm_key, self.wallet_name, self.wallet_path)

    def coldkey(self) -> str:
        return load_coldkey_address(self.wallet_name, self.wallet_path)


def _with_miner(command: Callable[..., None]) -> Callable[..., None]:
    @click.option(
        "--evm-key",
        envvar="NUMINOUS_EVM_KEY",
        default="default",
        show_default=True,
        help="EVM key of the wallet (btcli evm key list). Env var NUMINOUS_EVM_KEY.",
    )
    @wallet_options
    @functools.wraps(command)
    @naming_failures
    def wrapper(
        env: MinerEnv, wallet: str, hotkey: str, wallet_path: Path, evm_key: str, **arguments
    ) -> None:
        signer = load_hotkey(wallet, hotkey, wallet_path)
        command(_Miner(env, signer, hotkey, wallet, wallet_path, evm_key), **arguments)

    return wrapper


def _in_use(miner: _Miner) -> ListedVault:
    address = MinerClient(miner.env, miner.hotkey).get_vault_in_use()
    if address is None:
        fail(ExitCode.UNKNOWN_VAULT, "there is no vault to deposit into yet")

    vault = listed_vault(miner.env, address)
    if vault is None or vault.replaced_on:
        fail(
            ExitCode.UNKNOWN_VAULT,
            f"{address} is not a vault this version of numi can deposit into: update numi, and "
            "if it still says so do not send anything to it",
        )
    return vault


def _in_use_if_known(miner: _Miner) -> ListedVault | None:
    try:
        address = MinerClient(miner.env, miner.hotkey).get_vault_in_use()
    except (httpx.HTTPError, BackendRejected, ValueError):
        address = None
    known = listed_vault(miner.env, address) if address else None
    return known or next(iter(reversed(VAULTS[miner.env])), None)


class _Held(NamedTuple):
    listed: ListedVault
    account: Account
    paid_out_units: int

    def is_empty(self) -> bool:
        account = self.account
        held = account.free_units or account.locked_units or account.withdrawal.units
        return not (held or self.paid_out_units)

    def shown(self) -> dict[str, JsonValue]:
        paid_out = {"paid_out_alpha": in_alpha(self.paid_out_units)} if self.paid_out_units else {}
        return _balance(self.account) | paid_out

    def next_step(self, miner: _Miner) -> dict[str, JsonValue]:
        command = miner.withdraw_from(self.listed)
        pending = self.account.withdrawal.state in (WithdrawalState.WAITING, WithdrawalState.READY)
        if pending or self.paid_out_units:
            return {"to_withdraw": command}
        if self.account.free_units:
            return {"to_withdraw": f"{command} --amount {written_alpha(self.account.free_units)}"}
        return {}


def _held(miner: _Miner, listed: ListedVault) -> _Held:
    vault = miner.vault(listed)
    try:
        paid_out = vault.withdrawn_units(miner.evm_address())
    except EvmKeyUnavailable:
        paid_out = 0
    return _Held(listed, vault.account(), paid_out)


def _shown_withdrawal(withdrawal: Withdrawal) -> dict[str, JsonValue]:
    if withdrawal.state is WithdrawalState.NONE:
        return {"state": withdrawal.state}
    return {
        "state": withdrawal.state,
        "amount_alpha": in_alpha(withdrawal.units),
        "ready_at": withdrawal.ready_at.isoformat(),
        "expires_at": withdrawal.expires_at.isoformat(),
    }


def _balance(account: Account) -> dict[str, JsonValue]:
    return {
        "free_alpha": in_alpha(account.free_units),
        "locked_alpha": in_alpha(account.locked_units),
    }


def _elsewhere(miner: _Miner, besides: ListedVault) -> list[dict[str, JsonValue]]:
    others = [_held(miner, listed) for listed in VAULTS[miner.env] if listed != besides]
    return [
        {"vault": held.listed.address} | held.shown() | held.next_step(miner)
        for held in others
        if not held.is_empty()
    ]


def _read_after_sending(read: Callable[[], dict[str, JsonValue]]) -> dict[str, JsonValue]:
    try:
        return read()
    except (OSError, EvmRpcError) as error:
        return {"not_read": f"sent, but the chain did not answer after it ({error})"}


@click.group(name="vault")
def vault_group() -> None:
    """The alpha that backs your trades, held by a contract on the chain.

    \b
    It is moved by an EVM key of your wallet, never by your coldkey:
      btcli evm key new                    # create the key, once
      btcli evm fund                       # send it a little TAO, for the fees
      btcli stake transfer --dest <ss58>   # send its ss58 mirror the alpha to deposit
    The key's password is read from BT_WALLET_PASSWORD, or asked for in a terminal.
    """


@vault_group.command(name="status")
@_with_miner
def status_command(miner: _Miner) -> None:
    """Print everything this hotkey holds, in every vault there has been, as JSON.

    \b
    free_alpha can back new trades or be withdrawn, locked_alpha backs the
    positions you hold. "in_use" is the vault deposits go to. One that was
    replaced is shown while you hold something in it, with the command that
    takes it out. "evm_key_alpha" is what your EVM key holds outside the vaults,
    ready to deposit or to send home with numi vault withdraw --sweep. Needs no
    password.
    """
    in_use = _in_use_if_known(miner)
    vaults = []
    for listed in reversed(VAULTS[miner.env]):
        held = _held(miner, listed)
        if listed != in_use and held.is_empty():
            continue
        shown = {
            "vault": listed.address,
            "in_use": listed == in_use,
            "linked_to": held.account.wallet,
            **held.shown(),
            "withdrawal": _shown_withdrawal(held.account.withdrawal),
        }
        tell = listed != in_use or held.paid_out_units
        vaults.append(shown | (held.next_step(miner) if tell else {}))
    emit({"hotkey": miner.hotkey.ss58_address, **_held_by_the_key(miner), "vaults": vaults})


def _held_by_the_key(miner: _Miner) -> dict[str, JsonValue]:
    try:
        address = miner.evm_address()
    except EvmKeyUnavailable:
        return {"evm_key": None}
    if not VAULTS[miner.env]:
        return {"evm_key": address}
    units = miner.vault(VAULTS[miner.env][-1]).units_in_the_key(address)
    return {"evm_key": address, "evm_key_alpha": in_alpha(units)}


@vault_group.command(name="link")
@_with_miner
def link_command(miner: _Miner) -> None:
    """Link this hotkey to your EVM key, once per vault.

    Only the linked key can deposit for this hotkey and withdraw what it holds.
    One EVM key can be linked to all your hotkeys: run it once with each --hotkey.
    """
    listed = _in_use(miner)
    wallet = miner.unlock()
    transaction = miner.vault(listed).link(wallet)
    emit(
        {
            "hotkey": miner.hotkey.ss58_address,
            "vault": listed.address,
            "linked_to": wallet.address,
            "transaction": transaction,
        }
    )


@vault_group.command(name="deposit")
@click.option("--amount", "units", required=True, type=Alpha(), help="Alpha.")
@_with_miner
def deposit_command(miner: _Miner, units: int) -> None:
    """Deposit alpha held by your EVM key in the vault in use, to back your trades.

    When you still hold alpha in a vault that was replaced, "elsewhere" says so.
    """
    listed = _in_use(miner)
    vault = miner.vault(listed)
    transactions = vault.deposit(miner.unlock(), units)

    def now() -> dict[str, JsonValue]:
        elsewhere = _elsewhere(miner, listed)
        return _balance(vault.account()) | ({"elsewhere": elsewhere} if elsewhere else {})

    emit(
        {
            "hotkey": miner.hotkey.ss58_address,
            "vault": listed.address,
            "transactions": transactions,
            **_read_after_sending(now),
        }
    )


@vault_group.command(name="withdraw")
@click.option("--amount", "units", type=Alpha(), help="Alpha to ask for, once.")
@click.option("--cancel", is_flag=True, help="Give up the withdrawal that is pending.")
@click.option(
    "--sweep",
    is_flag=True,
    help="Send to your coldkey the alpha your EVM key holds outside the vaults.",
)
@click.option(
    "--vault",
    "address",
    help="A vault that was replaced (numi vault status). Default: the one in use.",
)
@_with_miner
def withdraw_command(
    miner: _Miner, units: int | None, cancel: bool, sweep: bool, address: str | None
) -> None:
    """Withdraw alpha from the vault to your coldkey. It takes two runs.

    \b
      numi vault withdraw --amount 10    # asks for it and says when it is ready
      numi vault withdraw                # once ready, takes it out
    "state" says what happened: requested, waiting (nothing was done, see
    ready_at), withdrawn or cancelled. One withdrawal at a time, and it is lost
    if it is not taken out by expires_at. Only the free balance can be asked for.
    """
    if sum((units is not None, cancel, sweep)) > 1:
        raise click.UsageError("--amount, --cancel and --sweep go one at a time")

    listed = listed_vault(miner.env, address) if address else _in_use_if_known(miner)
    if listed is None:
        fail(ExitCode.UNKNOWN_VAULT, "that is not a vault this version of numi knows")

    vault = miner.vault(listed)
    if sweep:
        done = _sweep(miner, vault)
    elif cancel:
        done = _cancel(miner, vault)
    elif units is not None:
        done = _ask(miner, vault, listed, units)
    else:
        done = _take_out(miner, vault, listed)
    emit({"hotkey": miner.hotkey.ss58_address, "vault": listed.address} | done)


def _sweep(miner: _Miner, vault: VaultClient) -> dict[str, JsonValue]:
    units = vault.units_in_the_key(miner.evm_address())
    if not units:
        fail(ExitCode.NO_WITHDRAWAL, "your EVM key holds no alpha on this hotkey")
    coldkey = miner.coldkey()
    transaction = vault.sweep(miner.unlock(), coldkey, units)
    return _withdrawn(units, coldkey, [transaction])


def _withdrawn(units: int, coldkey: str, transactions: list[str]) -> dict[str, JsonValue]:
    return {
        "state": "withdrawn",
        "amount_alpha": in_alpha(units),
        "sent_to": coldkey,
        "transactions": transactions,
    }


def _cancel(miner: _Miner, vault: VaultClient) -> dict[str, JsonValue]:
    pending = vault.account().withdrawal
    if pending.state is WithdrawalState.NONE:
        fail(ExitCode.NO_WITHDRAWAL, "there is no withdrawal to cancel")
    return {
        "state": "cancelled",
        "amount_alpha": in_alpha(pending.units),
        "transactions": [vault.cancel_withdrawal(miner.unlock())],
    }


def _ask(
    miner: _Miner, vault: VaultClient, listed: ListedVault, units: int
) -> dict[str, JsonValue]:
    pending = vault.account().withdrawal
    if pending.state in (WithdrawalState.WAITING, WithdrawalState.READY):
        fail(
            ExitCode.WITHDRAWAL_PENDING,
            f"a withdrawal of {written_alpha(pending.units)} alpha is already pending: take it out "
            f"with {miner.withdraw_from(listed)}, or give it up adding --cancel",
        )
    wallet = miner.unlock()
    transactions = []
    if pending.state is WithdrawalState.EXPIRED:
        transactions.append(vault.cancel_withdrawal(wallet))
    transactions.append(vault.request_withdrawal(wallet, units))
    asked = _read_after_sending(lambda: _shown_withdrawal(vault.account().withdrawal))
    return asked | {"state": "requested", "transactions": transactions}


def _take_out(miner: _Miner, vault: VaultClient, listed: ListedVault) -> dict[str, JsonValue]:
    account = vault.account()
    pending = account.withdrawal
    if pending.state is WithdrawalState.WAITING:
        return _shown_withdrawal(pending)
    if pending.state is WithdrawalState.EXPIRED:
        fail(ExitCode.NO_WITHDRAWAL, "the withdrawal expired: ask for it again with --amount")

    # left by a run that stopped after the vault paid
    left = vault.withdrawn_units(miner.evm_address())
    if pending.state is WithdrawalState.NONE and not left:
        elsewhere = [held.get("to_withdraw") for held in _elsewhere(miner, listed)]
        fail(
            ExitCode.NO_WITHDRAWAL,
            "there is no withdrawal pending: ask for one with --amount"
            + "".join(f". You also hold alpha in another vault: {how}" for how in elsewhere if how),
        )

    coldkey, wallet = miner.coldkey(), miner.unlock()
    transactions, paid = [], left
    if pending.state is WithdrawalState.READY:
        # the EVM key can serve other hotkeys: only what is paid now is sent
        due = min(pending.units, account.free_units)
        transaction, paid = vault.withdraw_to_the_key(wallet, due)
        transactions.append(transaction)
    transactions += vault.send_home(wallet, coldkey, paid)
    return _withdrawn(paid, coldkey, transactions)
