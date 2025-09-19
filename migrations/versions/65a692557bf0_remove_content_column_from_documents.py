"""remove content column from documents

Revision ID: 65a692557bf0
Revises: 7b847e1e4acf
Create Date: 2025-09-19 17:25:07.188432

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '65a692557bf0'
down_revision: Union[str, Sequence[str], None] = '7b847e1e4acf'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
