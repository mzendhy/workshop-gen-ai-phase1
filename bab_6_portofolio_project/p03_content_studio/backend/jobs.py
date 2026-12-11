import asyncio
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from backend.crew import ContentBrief, build_crew


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    id: str
    brief: ContentBrief
    model: Optional[str] = None
    status: JobStatus = JobStatus.PENDING
    progress: list[str] = field(default_factory=list)
    result: Optional[str] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None


class JobManager:
    """In-memory async job manager."""

    def __init__(self):
        self._jobs: dict[str, Job] = {}

    def create_job(self, brief: ContentBrief, model: Optional[str] = None) -> str:
        job_id = str(uuid.uuid4())[:8]
        self._jobs[job_id] = Job(id=job_id, brief=brief, model=model)
        return job_id

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    async def run_job(self, job_id: str) -> None:
        """Run a CrewAI crew in the background."""
        job = self._jobs.get(job_id)
        if not job:
            return

        job.status = JobStatus.RUNNING
        job.progress.append(f"[{self._ts()}] Starting content pipeline for: {job.brief.topic}")

        stages = [
            "🔍 Researcher gathering facts and statistics…",
            "✍️ Writer drafting the article…",
            "📝 Editor polishing content and improving flow…",
            "🎯 SEO Specialist optimising for search…",
        ]

        try:
            loop = asyncio.get_event_loop()

            async def progress_updater():
                for stage in stages:
                    await asyncio.sleep(3)
                    if job.status != JobStatus.RUNNING:
                        break
                    job.progress.append(f"[{self._ts()}] {stage}")

            progress_task = asyncio.create_task(progress_updater())
            crew = build_crew(job.brief, model=job.model)
            result = await loop.run_in_executor(None, crew.kickoff)

            job.status = JobStatus.COMPLETED
            await progress_task
            job.result = str(result)
            job.ended_at = time.time()
            job.progress.append(f"[{self._ts()}] ✅ Content pipeline completed.")
        except Exception as e:
            job.status = JobStatus.FAILED
            job.error = str(e)
            job.ended_at = time.time()
            job.progress.append(f"[{self._ts()}] ❌ Failed: {e}")

    def _ts(self) -> str:
        return time.strftime("%H:%M:%S")
