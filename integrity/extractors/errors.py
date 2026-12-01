from __future__ import annotations

from ..models import Status


class ExtractionError(Exception):
    """Expected, explainable extraction failure."""

    def __init__(self, status: Status, message: str):
        super().__init__(message)
        self.status = status
