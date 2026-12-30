"""Keep the hotkey of the vault that the share of each round goes to

Revision ID: 9b3f6d2e7a48
Revises: 4a7e2c8f6b15
Create Date: 2026-12-22 00:00:01.000000

"""

from typing import Sequence, Union

from alembic import op

revision: str = "9b3f6d2e7a48"
down_revision: Union[str, None] = "4a7e2c8f6b15"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
            ALTER TABLE dkg_rounds ADD COLUMN vault_hotkey TEXT
        """
    )
