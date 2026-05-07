from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field
import uuid


class JobStatus(str, Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"


class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=10, max_length=500)


class ProgressEvent(BaseModel):
    job_id: str
    event: str          # "agent_start" | "agent_done" | "task_done" | "crew_done" | "error"
    agent: Optional[str] = None
    message: str
    step: int           # 1, 2, 3
    total_steps: int = 3


class ResearchResult(BaseModel):
    research_report: str
    bias_analysis: str
    integral_synthesis: str


class Job(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    topic: str
    status: JobStatus = JobStatus.pending
    result: Optional[ResearchResult] = None
    error: Optional[str] = None
