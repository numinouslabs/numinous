from pathlib import Path

import pytest
from bittensor import Wallet


@pytest.fixture
def wallet_path(tmp_path: Path) -> Path:
    wallet = Wallet(name="miner", hotkey="default", path=str(tmp_path))
    wallet.regenerate_hotkey(
        seed="0x" + "03" * 32, use_password=False, overwrite=True, suppress=True
    )
    return tmp_path


@pytest.fixture
def environment(wallet_path: Path) -> dict[str, str]:
    return {
        "NUMINOUS_ENV": "test",
        "NUMINOUS_WALLET": "miner",
        "NUMINOUS_WALLET_PATH": str(wallet_path),
    }
