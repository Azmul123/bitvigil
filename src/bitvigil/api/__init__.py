"""FastAPI service and SQLite metadata index for BitVigil."""

from bitvigil.api.app import create_app
from bitvigil.api.db import MetadataStore

__all__ = ["MetadataStore", "create_app"]
