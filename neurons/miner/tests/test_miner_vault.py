import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
import rlp
from bittensor import Wallet
from bittensor.evm import EvmRpcError, create_evm_key, get_precompile, h160_to_ss58, ss58_to_pubkey
from bittensor_wallet import Keypair
from eth_abi import decode, encode
from eth_account import Account
from eth_utils import keccak

from neurons.miner.commands.common import ExitCode
from neurons.miner.tests.test_miner_commands import run
from neurons.miner.vault import link_message
from neurons.miner.vaults import VAULTS

MINER = Keypair.create_from_seed("0x" + "03" * 32)
KEY = "0x" + bytes(MINER.public_key).hex()
OLD, IN_USE = VAULTS["test"]
VAULT = IN_USE.address
VAULT_HOTKEY = ss58_to_pubkey(IN_USE.hotkey)
STAKING = get_precompile("staking-v2").address
NOW = int(datetime(2026, 12, 22, 18, tzinfo=timezone.utc).timestamp())
AN_HOUR, A_DAY = 3_600, 86_400
ALPHA = 10**9
PASSWORD = "a password"


def selector(signature: str) -> str:
    return "0x" + keccak(text=signature)[:4].hex()


class Chain:
    def __init__(self) -> None:
        self.linked_to = "0x" + "00" * 20
        self.free = 0
        self.locked = 0
        self.withdrawal = (0, 0, 0)
        self.locks_posted_until = NOW
        self.staked: dict[tuple[str, str], int] = {}
        self.sent: list[tuple[str, tuple]] = []
        self.refuses: dict[str, str] = {}
        self.paused = False
        self.vault_hotkey = VAULT_HOTKEY
        self.fails_reading_after: str | None = None
        self.loses_a_unit = False
        self.old_free = 0
        self.gas_price = 1
        self.chain_id = 945
        self.drops_after_sending: str | None = None

    def call(self, method: str, params: list | None = None) -> object:
        if method == "eth_call":
            if self.sent and self.sent[-1][0] == self.fails_reading_after:
                raise EvmRpcError(-32000, "too many requests")
            return "0x" + self._read(params[0]["to"], params[0]["data"]).hex()
        if method == "eth_estimateGas":
            name = self._function(params[0]["data"])[0]
            if name in self.refuses:
                data = selector(f"{self.refuses[name]}()")
                raise EvmRpcError(3, "execution reverted", data)
            return "0x5208"
        if method == "eth_sendRawTransaction":
            return self._execute(params[0])
        if method == "eth_getTransactionReceipt" and self.sent[-1][0] == self.drops_after_sending:
            raise ConnectionError("the node went away")
        return {
            "eth_getBlockByNumber": {"timestamp": hex(NOW)},
            "eth_gasPrice": hex(self.gas_price),
            "eth_getTransactionCount": hex(len(self.sent)),
            "eth_chainId": hex(self.chain_id),
            "eth_getTransactionReceipt": {
                "status": "0x1",
                "blockNumber": "0x1",
                "gasUsed": "0x5208",
            },
        }[method]

    def _read(self, to: str, data: str) -> bytes:
        name, values = self._function(data)
        if to == OLD.address:
            types, answer = {
                "walletOf": (["address"], [self.linked_to]),
                "withdrawalOf": (["uint128", "uint64", "uint64"], (0, 0, 0)),
                "free": (["uint256"], [self.old_free]),
                "locked": (["uint256"], [0]),
            }[name]
            return encode(types, answer)
        if name == "getStake":
            return encode(["uint256"], [self.staked.get((values[0], values[1]), 0)])
        types, answer = {
            "walletOf": (["address"], [self.linked_to]),
            "free": (["uint256"], [self.free]),
            "locked": (["uint256"], [self.locked]),
            "withdrawalOf": (["uint128", "uint64", "uint64"], self.withdrawal),
            "locksPostedUntil": (["uint64"], [self.locks_posted_until]),
            "paused": (["bool"], [self.paused]),
            "vaultHotkey": (["bytes32"], [bytes.fromhex(self.vault_hotkey[2:])]),
        }[name]
        return encode(types, answer)

    def _function(self, data: str) -> tuple[str, list]:
        for signature in (
            "walletOf(bytes32)",
            "free(bytes32)",
            "locked(bytes32)",
            "withdrawalOf(bytes32)",
            "locksPostedUntil()",
            "paused()",
            "vaultHotkey()",
            "link(bytes32,bytes32,bytes32)",
            "deposit(bytes32,uint256)",
            "requestWithdrawal(bytes32,uint128)",
            "cancelWithdrawal(bytes32)",
            "withdraw(bytes32)",
            "getStake(bytes32,bytes32,uint256)",
            "approve(address,uint256,uint256)",
            "moveStake(bytes32,bytes32,uint256,uint256,uint256)",
            "transferStake(bytes32,bytes32,uint256,uint256,uint256)",
        ):
            if data.startswith(selector(signature)):
                name, _, takes = signature.rstrip(")").partition("(")
                values = decode(takes.split(",") if takes else [], bytes.fromhex(data[10:]))
                return name, ["0x" + v.hex() if isinstance(v, bytes) else v for v in values]
        raise AssertionError(f"an unknown call: {data[:10]}")

    def _execute(self, raw: str) -> str:
        sender = Account.recover_transaction(raw).lower()
        *_, to, _, data, _, _, _ = rlp.decode(bytes.fromhex(raw.removeprefix("0x")))
        name, values = self._function("0x" + data.hex())
        at_the_vault = name in (
            "link",
            "deposit",
            "requestWithdrawal",
            "cancelWithdrawal",
            "withdraw",
        )
        assert "0x" + to.hex() == (VAULT.lower() if at_the_vault else STAKING)
        self.sent.append((name, tuple(values)))
        coldkey = ss58_to_pubkey(h160_to_ss58(sender))
        if name == "transferStake":
            self.staked[(values[1], coldkey)] -= values[4]
        if name == "link":
            self.linked_to = sender
        if name == "moveStake":
            origin, destination, _, _, units = values
            self.staked[(origin, coldkey)] -= units
            arrives = units - int(self.loses_a_unit)
            self.staked[(destination, coldkey)] = (
                self.staked.get((destination, coldkey), 0) + arrives
            )
        if name == "deposit":
            self.staked[(VAULT_HOTKEY, coldkey)] -= values[1]
            self.free += values[1]
        if name == "requestWithdrawal":
            self.withdrawal = (values[1], NOW, NOW + AN_HOUR)
        if name == "cancelWithdrawal":
            self.withdrawal = (0, 0, 0)
        if name == "withdraw":
            self.free -= self.withdrawal[0]
            held = self.staked.get((VAULT_HOTKEY, coldkey), 0)
            self.staked[(VAULT_HOTKEY, coldkey)] = held + self.withdrawal[0]
            self.withdrawal = (0, 0, 0)
        return "0x" + f"{len(self.sent):064x}"


@pytest.fixture
def chain(monkeypatch) -> Chain:
    chain = Chain()
    monkeypatch.setattr("bittensor.evm.rpc.EvmRpc.call", lambda _, *asked: chain.call(*asked))
    monkeypatch.setattr("neurons.miner.client.MinerClient.get_vault_in_use", lambda _: VAULT)
    return chain


@pytest.fixture
def owner(wallet_path: Path, environment: dict[str, str]) -> str:
    Wallet(name="miner", hotkey="default", path=str(wallet_path)).create_new_coldkey(
        use_password=False, overwrite=True, suppress=True
    )
    environment["BT_WALLET_PASSWORD"] = PASSWORD
    return create_evm_key("default", "miner", str(wallet_path), password=PASSWORD).address


def coldkey_of(address: str) -> str:
    return ss58_to_pubkey(h160_to_ss58(address))


def printed(result) -> dict:
    return json.loads(result.output)


def test_the_link_is_signed_for_this_vault_hotkey_and_key(
    chain: Chain, owner: str, environment: dict[str, str]
):
    result = run(["vault", "link"], environment)

    ((name, (key, r, s)),) = chain.sent
    message = link_message(945, VAULT, MINER, owner)
    assert (result.exit_code, name, key) == (ExitCode.OK, "link", KEY)
    assert MINER.verify(message, bytes.fromhex(r[2:] + s[2:]))
    assert message != link_message(964, VAULT, MINER, owner)


class TestDeposit:
    def test_what_is_missing_on_the_vaults_hotkey_is_moved_there_first(
        self, chain: Chain, owner: str, environment: dict[str, str]
    ):
        chain.linked_to = owner.lower()
        chain.staked = {
            (KEY, coldkey_of(owner)): 20 * ALPHA,
            (VAULT_HOTKEY, coldkey_of(owner)): 2 * ALPHA,
        }

        result = run(["vault", "deposit", "--amount", "5.5"], environment)

        moved, approved, deposited = chain.sent
        assert result.exit_code == ExitCode.OK
        assert moved == ("moveStake", (KEY, VAULT_HOTKEY, 155, 155, 3_500_000_000))
        assert approved == ("approve", (VAULT.lower(), 155, 5_500_000_000))
        assert deposited == ("deposit", (KEY, 5_500_000_000))
        assert printed(result)["free_alpha"] == 5.5

    @pytest.mark.parametrize(
        "linked, held, code",
        [(False, 20, ExitCode.VAULT_REFUSED), (True, 1, ExitCode.NOT_ENOUGH_ALPHA)],
    )
    def test_nothing_is_moved_when_it_cannot_end_in_a_deposit(
        self, chain: Chain, owner: str, environment: dict[str, str], linked, held, code
    ):
        chain.linked_to = owner.lower() if linked else chain.linked_to
        chain.staked = {(KEY, coldkey_of(owner)): held * ALPHA}

        result = run(["vault", "deposit", "--amount", "5"], environment)

        assert (result.exit_code, chain.sent) == (code, [])

    def test_a_paused_vault_leaves_the_alpha_where_it_is(
        self, chain: Chain, owner: str, environment: dict[str, str]
    ):
        chain.linked_to, chain.paused = owner.lower(), True
        chain.staked = {(KEY, coldkey_of(owner)): 20 * ALPHA}

        result = run(["vault", "deposit", "--amount", "5"], environment)

        assert (result.exit_code, chain.sent) == (ExitCode.VAULT_REFUSED, [])

    @pytest.mark.parametrize("served", ["0x" + "11" * 20, None])
    def test_a_vault_that_is_not_on_the_list_is_never_sent_anything(
        self, chain: Chain, owner: str, environment: dict[str, str], monkeypatch, served
    ):
        monkeypatch.setattr("neurons.miner.client.MinerClient.get_vault_in_use", lambda _: served)

        result = run(["vault", "deposit", "--amount", "5"], environment)

        assert (result.exit_code, chain.sent) == (ExitCode.UNKNOWN_VAULT, [])


class TestWithdraw:
    def test_the_first_run_asks_and_the_next_one_waits(
        self, chain: Chain, owner: str, environment: dict[str, str]
    ):
        chain.locks_posted_until = NOW - 1

        asked = run(["vault", "withdraw", "--amount", "2.5"], environment)
        waiting = run(["vault", "withdraw"], environment)

        assert chain.sent == [("requestWithdrawal", (KEY, 2_500_000_000))]
        assert (printed(asked)["state"], printed(waiting)["state"]) == ("requested", "waiting")
        ready_at = datetime.fromisoformat(printed(asked)["ready_at"])
        assert ready_at.timestamp() == NOW + AN_HOUR

    @pytest.mark.parametrize(
        "asked_ago, locks_posted, state",
        [
            (2 * AN_HOUR, True, "ready"),
            (2 * AN_HOUR, False, "waiting"),
            (7 * A_DAY, False, "ready"),
            (14 * A_DAY + 1, True, "expired"),
        ],
    )
    def test_when_a_withdrawal_can_be_taken_out(
        self, chain: Chain, owner: str, environment: dict[str, str], asked_ago, locks_posted, state
    ):
        asked = NOW - asked_ago
        chain.withdrawal = (ALPHA, asked, asked + AN_HOUR)
        chain.locks_posted_until = asked + int(locks_posted)

        (held,) = printed(run(["vault", "status"], environment))["vaults"]
        assert held["withdrawal"]["state"] == state

    def test_a_ready_one_ends_on_the_coldkey_staked_on_its_own_hotkey(
        self, chain: Chain, owner: str, environment: dict[str, str], wallet_path: Path
    ):
        chain.free = 9 * ALPHA
        chain.withdrawal = (2 * ALPHA, NOW - 2 * AN_HOUR, NOW - AN_HOUR)
        # alpha the key already held, on this hotkey or on its way for another, stays where it is
        chain.staked = {
            (KEY, coldkey_of(owner)): 7 * ALPHA,
            (VAULT_HOTKEY, coldkey_of(owner)): 5 * ALPHA,
        }

        result = run(["vault", "withdraw"], environment)

        home = Wallet(name="miner", path=str(wallet_path)).coldkeypub.ss58_address
        assert [name for name, _ in chain.sent] == ["withdraw", "moveStake", "transferStake"]
        assert chain.sent[-1][1] == (ss58_to_pubkey(home), KEY, 155, 155, 2 * ALPHA)
        assert (printed(result)["state"], printed(result)["sent_to"]) == ("withdrawn", home)

    def test_a_run_that_stopped_after_the_vault_paid_is_finished(
        self, chain: Chain, owner: str, environment: dict[str, str]
    ):
        chain.staked = {(VAULT_HOTKEY, coldkey_of(owner)): 2 * ALPHA}

        result = run(["vault", "withdraw"], environment)

        assert [name for name, _ in chain.sent] == ["moveStake", "transferStake"]
        assert printed(result)["amount_alpha"] == 2

    def test_alpha_stranded_in_the_key_is_swept_home(
        self, chain: Chain, owner: str, environment: dict[str, str]
    ):
        chain.staked = {(KEY, coldkey_of(owner)): 2 * ALPHA}

        result = run(["vault", "withdraw", "--sweep"], environment)

        ((name, values),) = chain.sent
        assert (name, values[1], values[4]) == ("transferStake", KEY, 2 * ALPHA)
        assert printed(result)["state"] == "withdrawn"

    def test_alpha_the_vault_paid_and_was_not_sent_home_is_shown(
        self, chain: Chain, owner: str, environment: dict[str, str]
    ):
        chain.staked = {(VAULT_HOTKEY, coldkey_of(owner)): 2 * ALPHA}

        (held,) = printed(run(["vault", "status"], environment))["vaults"]

        assert held["paid_out_alpha"] == 2
        assert held["to_withdraw"].endswith(f"--vault {VAULT}")

    def test_a_unit_lost_on_the_way_does_not_stop_it(
        self, chain: Chain, owner: str, environment: dict[str, str]
    ):
        chain.free, chain.loses_a_unit = 9 * ALPHA, True
        chain.withdrawal = (2 * ALPHA, NOW - 2 * AN_HOUR, NOW - AN_HOUR)

        result = run(["vault", "withdraw"], environment)

        assert result.exit_code == ExitCode.OK
        assert chain.sent[-1][1][4] == 2 * ALPHA - 1

    def test_an_expired_one_is_given_up_before_asking_again(
        self, chain: Chain, owner: str, environment: dict[str, str]
    ):
        long_ago = NOW - int(timedelta(days=15).total_seconds())
        chain.withdrawal = (ALPHA, long_ago, long_ago + AN_HOUR)

        result = run(["vault", "withdraw", "--amount", "3"], environment)

        assert [name for name, _ in chain.sent] == ["cancelWithdrawal", "requestWithdrawal"]
        assert printed(result)["amount_alpha"] == 3

    @pytest.mark.parametrize(
        "arguments, pending, code",
        [
            (["--amount", "1"], True, ExitCode.WITHDRAWAL_PENDING),
            ([], False, ExitCode.NO_WITHDRAWAL),
            (["--cancel"], False, ExitCode.NO_WITHDRAWAL),
            (["--cancel", "--amount", "1"], True, 2),
        ],
    )
    def test_what_makes_no_sense_changes_nothing(
        self, chain: Chain, owner: str, environment: dict[str, str], arguments, pending, code
    ):
        chain.withdrawal = (ALPHA, NOW, NOW + AN_HOUR) if pending else (0, 0, 0)

        result = run(["vault", "withdraw", *arguments], environment)

        assert (result.exit_code, chain.sent) == (code, [])

    def test_a_refusal_of_the_vault_is_explained_and_nothing_is_sent(
        self, chain: Chain, owner: str, environment: dict[str, str]
    ):
        chain.refuses["requestWithdrawal"] = "AboveTheFreeBalance"

        result = run(["vault", "withdraw", "--amount", "50"], environment)

        assert (result.exit_code, chain.sent) == (ExitCode.VAULT_REFUSED, [])
        assert "more than the free balance" in printed(result)["message"]


@pytest.mark.parametrize(
    "password, problem", [("wrong", "wrong password"), ("", "no password available")]
)
def test_the_password_of_the_key_is_needed_to_send(
    chain: Chain, owner: str, environment: dict[str, str], password: str, problem: str
):
    environment["BT_WALLET_PASSWORD"] = password

    result = run(["vault", "link"], environment)

    assert (result.exit_code, chain.sent) == (ExitCode.WALLET_UNAVAILABLE, [])
    assert problem in printed(result)["message"]


def test_the_status_needs_no_evm_key(chain: Chain, environment: dict[str, str]):
    chain.free, chain.locked = 3 * ALPHA, ALPHA // 2

    result = run(["vault", "status"], environment)

    assert result.exit_code == ExitCode.OK
    assert printed(result) == {
        "hotkey": MINER.ss58_address,
        "evm_key": None,
        "vaults": [
            {
                "vault": VAULT,
                "in_use": True,
                "linked_to": None,
                "free_alpha": 3.0,
                "locked_alpha": 0.5,
                "withdrawal": {"state": "none"},
            }
        ],
    }


class TestAReplacedVault:
    def test_what_is_left_in_it_is_shown_with_how_to_take_it_out(
        self, chain: Chain, owner: str, environment: dict[str, str]
    ):
        chain.old_free = 12_500_000_009
        chain.staked = {(KEY, coldkey_of(owner)): 3 * ALPHA}

        shown = printed(run(["vault", "status"], environment))

        in_use, old = shown["vaults"]
        assert (in_use["vault"], in_use["in_use"], "to_withdraw" in in_use) == (VAULT, True, False)
        assert (old["vault"], old["in_use"], old["free_alpha"]) == (
            OLD.address,
            False,
            12.500000009,
        )
        assert old["to_withdraw"].startswith("numi vault withdraw --env test --wallet miner")
        assert old["to_withdraw"].endswith(f"--vault {OLD.address} --amount 12.500000009")
        assert shown["evm_key_alpha"] == 3

    def test_a_withdrawal_from_the_one_in_use_names_the_other(
        self, chain: Chain, owner: str, environment: dict[str, str]
    ):
        chain.old_free = ALPHA

        result = run(["vault", "withdraw"], environment)

        assert result.exit_code == ExitCode.NO_WITHDRAWAL
        assert OLD.address in printed(result)["message"]

    @pytest.mark.parametrize("command", [["link"], ["deposit", "--amount", "5"]])
    def test_nothing_is_sent_to_it_even_when_the_backend_asks(
        self, chain: Chain, owner: str, environment: dict[str, str], monkeypatch, command
    ):
        served = "neurons.miner.client.MinerClient.get_vault_in_use"
        monkeypatch.setattr(served, lambda _: OLD.address)

        result = run(["vault", *command], environment)

        assert (result.exit_code, chain.sent) == (ExitCode.UNKNOWN_VAULT, [])

    @pytest.mark.parametrize("answer", [httpx.ConnectError("down"), "0x" + "11" * 20, None])
    def test_the_balance_is_shown_whatever_the_backend_answers(
        self, chain: Chain, environment: dict[str, str], monkeypatch, answer
    ):
        def served(_):
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr("neurons.miner.client.MinerClient.get_vault_in_use", served)
        chain.free = ALPHA

        ((held),) = printed(run(["vault", "status"], environment))["vaults"]

        assert (held["vault"], held["free_alpha"]) == (VAULT, 1)


class TestAnUntrustedNode:
    @pytest.mark.parametrize(
        "arguments", [["deposit", "--amount", "5"], ["withdraw", "--amount", "1"]]
    )
    def test_what_was_sent_is_printed_when_it_stops_answering_after(
        self, chain: Chain, owner: str, environment: dict[str, str], arguments
    ):
        chain.linked_to = owner.lower()
        chain.staked = {(VAULT_HOTKEY, coldkey_of(owner)): 5 * ALPHA}
        chain.fails_reading_after = "deposit" if arguments[0] == "deposit" else "requestWithdrawal"

        result = run(["vault", *arguments], environment)

        assert result.exit_code == ExitCode.OK
        assert printed(result)["transactions"][-1] == "0x" + f"{len(chain.sent):064x}"
        assert "not_read" in printed(result)

    def test_a_vault_with_another_hotkey_gets_nothing(
        self, chain: Chain, owner: str, environment: dict[str, str]
    ):
        chain.linked_to, chain.vault_hotkey = owner.lower(), "0x" + "bb" * 32
        chain.staked = {(KEY, coldkey_of(owner)): 20 * ALPHA}

        result = run(["vault", "deposit", "--amount", "5"], environment)

        assert (result.exit_code, chain.sent) == (ExitCode.VAULT_REFUSED, [])

    @pytest.mark.parametrize(
        "lie, problem",
        [({"gas_price": 10**15}, "far above the usual"), ({"chain_id": 964}, "not 945")],
    )
    def test_its_fee_and_its_chain_are_not_taken_on_trust(
        self, chain: Chain, owner: str, environment: dict[str, str], lie, problem
    ):
        vars(chain).update(lie)

        result = run(["vault", "link"], environment)

        assert (result.exit_code, chain.sent) == (ExitCode.VAULT_REFUSED, [])
        assert problem in printed(result)["message"]

    def test_one_that_goes_away_after_sending_leaves_the_transaction_named(
        self, chain: Chain, owner: str, environment: dict[str, str]
    ):
        chain.linked_to = owner.lower()
        chain.staked = {(VAULT_HOTKEY, coldkey_of(owner)): 5 * ALPHA}
        chain.drops_after_sending = "deposit"

        result = run(["vault", "deposit", "--amount", "5"], environment)

        assert result.exit_code == ExitCode.UNCONFIRMED
        assert "may have gone through" in printed(result)["message"]
        assert "0x" + f"{2:064x}" in printed(result)["message"]
