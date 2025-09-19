"""remove content column from documents

Revision ID: 7b847e1e4acf
Revises: 7af1518216bf
Create Date: 2025-09-19 17:23:28.104900

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '7b847e1e4acf'
down_revision: Union[str, Sequence[str], None] = '7af1518216bf'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
