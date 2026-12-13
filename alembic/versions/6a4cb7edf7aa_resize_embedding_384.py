"""resize_embedding_384

Revision ID: 6a4cb7edf7aa
Revises: 2053b1dcac50
Create Date: 2026-12-14 00:36:26.247427

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "6a4cb7edf7aa"
down_revision: str | Sequence[str] | None = "2053b1dcac50"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute("ALTER TABLE document_chunks ALTER COLUMN embedding TYPE vector(384);")


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("ALTER TABLE document_chunks ALTER COLUMN embedding TYPE vector(1536);")
