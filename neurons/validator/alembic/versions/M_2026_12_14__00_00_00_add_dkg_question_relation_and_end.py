"""Keep the relation a closed graph forecasting question asks about and each question's own end

Revision ID: 3e8b5d2a9c47
Revises: 9a4d2e7c5b18
Create Date: 2026-12-14 00:00:00.000000

"""

from typing import Sequence, Union

from alembic import op

revision: str = "3e8b5d2a9c47"
down_revision: Union[str, None] = "9a4d2e7c5b18"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
            ALTER TABLE dkg_questions ADD COLUMN relation TEXT
        """
    )
    op.execute(
        """
            ALTER TABLE dkg_questions ADD COLUMN horizon_end_at DATETIME
        """
    )
    op.execute(
        """
            UPDATE dkg_questions
            SET horizon_end_at = (
                SELECT horizon_end_at FROM dkg_rounds
                WHERE dkg_rounds.round_id = dkg_questions.round_id
            )
        """
    )
