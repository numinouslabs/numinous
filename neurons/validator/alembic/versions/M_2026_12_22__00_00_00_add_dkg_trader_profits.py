"""Keep the vault of each market, the profit of each trader and which results were replayed

Revision ID: 4a7e2c8f6b15
Revises: 8d2f5a1c9e74
Create Date: 2026-12-22 00:00:00.000000

"""

from typing import Sequence, Union

from alembic import op

revision: str = "4a7e2c8f6b15"
down_revision: Union[str, None] = "8d2f5a1c9e74"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
            ALTER TABLE dkg_markets ADD COLUMN replayed_version INTEGER
        """
    )
    # the markets held were read before they carried their vault: everything is pulled again
    for table in ("dkg_market_payouts", "dkg_market_trades", "dkg_markets"):
        op.execute(f"DELETE FROM {table}")
    op.execute(
        """
            ALTER TABLE dkg_markets ADD COLUMN vault_address TEXT NOT NULL DEFAULT ''
        """
    )
    op.execute(
        """
            CREATE TABLE IF NOT EXISTS dkg_market_pulls (
                started_at DATETIME NOT NULL,
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """
    )
    op.execute(
        """
            CREATE TABLE IF NOT EXISTS dkg_trader_scorings (
                scored_at DATETIME NOT NULL PRIMARY KEY,
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """
    )
    op.execute(
        """
            CREATE TABLE IF NOT EXISTS dkg_trader_profits (
                miner_uid INTEGER NOT NULL,
                miner_hotkey TEXT NOT NULL,
                scored_at DATETIME NOT NULL,
                profit_units INTEGER NOT NULL,
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (scored_at, miner_uid, miner_hotkey)
            )
        """
    )
