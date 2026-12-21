"""0001_baseline

Baseline migration. Creates nothing - establishes the migration chain so that
`alembic upgrade head` has a known-good starting point before Day 2 adds tables.

Revision ID: 0001_baseline
Revises:
Create Date: 2026-12-18

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0001_baseline"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
