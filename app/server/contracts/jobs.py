# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


###############################################################################
class JobStartResponse(BaseModel):
    job_id: str
    job_type: str
    status: str
    message: str
    poll_interval: float = 1.0
    subject: str | None = None


###############################################################################
class JobStatusResponse(BaseModel):
    job_id: str
    job_type: str
    status: str
    progress: float
    result: dict[str, Any] | None = None
    error: str | None = None
    subject: str | None = None
    cancel_requested: bool = False


###############################################################################
class JobSummaryResponse(BaseModel):
    job_id: str
    job_type: str
    status: str
    progress: float
    error: str | None = None
    created_at: float
    subject: str | None = None
    cancel_requested: bool = False
