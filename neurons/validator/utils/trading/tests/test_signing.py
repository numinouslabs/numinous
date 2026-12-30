from datetime import UTC, datetime
from uuid import UUID

from neurons.validator.utils.trading.signing import Vault, trade_message

VAULT = Vault(945, "0xA58440fDcA1E9dA0830EDC2DD9856f9a5371aa11")
OTHER_VAULT = Vault(945, "0xb9e94BB8b882548fDE94D9936Ba1F9aB25709288")
OTHER_CHAIN = Vault(964, VAULT.address)
MARKET = UUID("5f0c1a52-9a3e-4a51-8f0e-2b7d6c1e9a10")
OTHER_MARKET = UUID("5f0c1a52-9a3e-4a51-8f0e-2b7d6c1e9a11")
UNTIL = datetime(2026, 12, 17, 14, 0, 30, tzinfo=UTC)
LATER = datetime(2026, 12, 17, 14, 1, 30, tzinfo=UTC)
LIMIT = 35_000_000_000
NUMBERS = ["0.10", "2", "0"]


# both hashes were read from tradeMessage of the vault deployed at VAULT.address
def test_a_trade_is_signed_over_the_hash_the_vault_computes():
    message = trade_message(VAULT, MARKET, 4, UNTIL, NUMBERS, LIMIT)

    assert message.hex() == ("d7b9fb6cda1291f72e832b7fccdb051249825c94889b4e80e8a273aac6ded544")


def test_an_exit_is_signed_over_the_hash_the_vault_computes():
    message = trade_message(VAULT, MARKET, 4, UNTIL, None, LIMIT)

    assert message.hex() == ("8fde7fd502636cff71eb922a4b59ba1b0ff1d5755f27e6f426ebf50bc5e28348")


def test_no_trade_reads_as_an_exit_or_as_another_trade():
    signed = {
        trade_message(VAULT, MARKET, 4, UNTIL, None, LIMIT),
        trade_message(VAULT, MARKET, 4, UNTIL, NUMBERS, LIMIT),
        trade_message(VAULT, MARKET, 4, UNTIL, ["0.10", "20"], LIMIT),
        trade_message(VAULT, MARKET, 4, UNTIL, [], LIMIT),
        trade_message(VAULT, MARKET, 41, UNTIL, NUMBERS, LIMIT),
        trade_message(VAULT, MARKET, 4, LATER, NUMBERS, LIMIT),
        trade_message(VAULT, MARKET, 4, UNTIL, NUMBERS, LIMIT + 1),
        trade_message(VAULT, OTHER_MARKET, 4, UNTIL, NUMBERS, LIMIT),
        trade_message(OTHER_VAULT, MARKET, 4, UNTIL, NUMBERS, LIMIT),
        trade_message(OTHER_CHAIN, MARKET, 4, UNTIL, NUMBERS, LIMIT),
    }

    assert len(signed) == 10
