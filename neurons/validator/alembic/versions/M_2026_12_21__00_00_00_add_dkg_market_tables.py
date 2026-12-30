"""Keep the markets, their trades and their results, and the vault's share of weight of each round

Revision ID: 6c1e9f4b7d30
Revises: 3e8b5d2a9c47
Create Date: 2026-12-21 00:00:00.000000

"""

from typing import Sequence, Union

from alembic import op

revision: str = "6c1e9f4b7d30"
down_revision: Union[str, None] = "3e8b5d2a9c47"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
            ALTER TABLE dkg_rounds ADD COLUMN vault_share REAL NOT NULL DEFAULT 0
        """
    )
    op.execute(
        """
            CREATE TABLE IF NOT EXISTS dkg_markets (
                market_id TEXT NOT NULL PRIMARY KEY,
                head_id TEXT NOT NULL,
                relation TEXT NOT NULL,
                tail_id TEXT NOT NULL,
                place_id TEXT,
                opens_at DATETIME NOT NULL,
                ends_at DATETIME NOT NULL,
                opening_price TEXT NOT NULL,
                liquidity TEXT NOT NULL,
                subsidy_units INTEGER NOT NULL,
                outcome INTEGER,
                reported_at DATETIME,
                closed_at DATETIME,
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """
    )
    op.execute(
        """
            CREATE INDEX IF NOT EXISTS idx_dkg_markets_opens_at ON dkg_markets (opens_at)
        """
    )
    op.execute(
        """
            CREATE INDEX IF NOT EXISTS idx_dkg_markets_closed_at ON dkg_markets (closed_at)
        """
    )
    op.execute(
        """
            CREATE TABLE IF NOT EXISTS dkg_market_trades (
                number INTEGER NOT NULL PRIMARY KEY,
                market_id TEXT NOT NULL,
                miner_uid INTEGER NOT NULL,
                miner_hotkey TEXT NOT NULL,
                shares TEXT,
                price TEXT NOT NULL,
                price_version INTEGER NOT NULL,
                valid_until DATETIME NOT NULL,
                limit_units INTEGER NOT NULL,
                signature TEXT NOT NULL,
                executed_at DATETIME NOT NULL,
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """
    )
    op.execute(
        """
            CREATE INDEX IF NOT EXISTS idx_dkg_market_trades_market
                ON dkg_market_trades (market_id, price_version)
        """
    )
    op.execute(
        """
            CREATE TABLE IF NOT EXISTS dkg_market_payouts (
                market_id TEXT NOT NULL,
                miner_uid INTEGER NOT NULL,
                miner_hotkey TEXT NOT NULL,
                payout_units INTEGER NOT NULL,
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (market_id, miner_hotkey)
            )
        """
    )
