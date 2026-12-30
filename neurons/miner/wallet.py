from pathlib import Path

from bittensor.evm import get_evm_key_info, unlock_evm_key
from bittensor_wallet import Keypair
from bittensor_wallet.keyfile import Keyfile
from eth_account.signers.local import LocalAccount

DEFAULT_WALLET_PATH = Path.home() / ".bittensor" / "wallets"


class HotkeyNotFound(Exception):
    pass


class ColdkeyNotFound(Exception):
    pass


class EvmKeyUnavailable(Exception):
    pass


def load_hotkey(wallet_name: str, hotkey_name: str, wallet_path: Path) -> Keypair:
    hotkeys = wallet_path.expanduser() / wallet_name / "hotkeys"
    candidates = [hotkeys / f"{hotkey_name}.json", hotkeys / hotkey_name]
    hotkey_file = next((candidate for candidate in candidates if candidate.is_file()), None)
    if hotkey_file is None:
        raise HotkeyNotFound(f"no hotkey file at {hotkeys / hotkey_name}(.json)")

    return Keyfile(path=str(hotkey_file)).keypair


def evm_address(name: str, wallet_name: str, wallet_path: Path) -> str:
    try:
        return get_evm_key_info(name, wallet_name, str(wallet_path)).address
    except ValueError as error:
        raise EvmKeyUnavailable(str(error)) from None


def unlock_evm_wallet(name: str, wallet_name: str, wallet_path: Path) -> LocalAccount:
    try:
        return unlock_evm_key(name, wallet_name, str(wallet_path))
    except ValueError as error:
        if "MAC mismatch" in str(error):
            raise EvmKeyUnavailable(f"wrong password for the EVM key {name!r}") from None
        raise EvmKeyUnavailable(str(error)) from None


def load_coldkey_address(wallet_name: str, wallet_path: Path) -> str:
    public_file = wallet_path.expanduser() / wallet_name / "coldkeypub.txt"
    if not public_file.is_file():
        raise ColdkeyNotFound(f"no public coldkey at {public_file}, to send the alpha to")

    return Keyfile(path=str(public_file)).keypair.ss58_address
