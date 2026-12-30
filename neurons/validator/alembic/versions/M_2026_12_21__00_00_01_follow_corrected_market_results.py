"""Keep the version of each market's result and when it was decided, so a corrected result is followed

Revision ID: 8d2f5a1c9e74
Revises: 6c1e9f4b7d30
Create Date: 2026-12-21 00:00:01.000000

"""

from typing import Sequence, Union

from alembic import op

revision: str = "8d2f5a1c9e74"
down_revision: Union[str, None] = "6c1e9f4b7d30"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
            DROP INDEX IF EXISTS idx_dkg_markets_closed_at
        """
    )
    op.execute(
        """
            ALTER TABLE dkg_markets RENAME COLUMN closed_at TO result_decided_at
        """
    )
    op.execute(
        """
            ALTER TABLE dkg_markets ADD COLUMN result_version INTEGER
        """
    )
    op.execute(
        """
            CREATE INDEX IF NOT EXISTS idx_dkg_markets_result_decided_at
                ON dkg_markets (result_decided_at)
        """
    )
    # the results held were read before they carried a version: they are pulled again from the start
    op.execute(
        """
            UPDATE dkg_markets SET outcome = NULL, reported_at = NULL, result_decided_at = NULL
        """
    )
    op.execute(
        """
            DELETE FROM dkg_market_payouts
        """
    )
