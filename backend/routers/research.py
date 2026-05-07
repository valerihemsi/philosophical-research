import asyncio
import json
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from models import ResearchRequest, Job
from services.crew_runner import (
    create_job,
    get_job,
    register_queue,
    unregister_queue,
    start_crew_background,
)

router = APIRouter(prefix="/research", tags=["research"])


@router.post("", response_model=dict)
async def start_research(body: ResearchRequest):
    """Yeni araştırma başlat — job_id döner."""
    job = create_job(body.topic)
    loop = asyncio.get_event_loop()
    start_crew_background(job.id, body.topic, loop)
    return {"job_id": job.id, "status": job.status}


@router.get("/{job_id}")
async def get_research(job_id: str):
    """Tamamlanmış araştırmayı getir."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job bulunamadı")
    if job.status == "failed":
        raise HTTPException(status_code=500, detail=job.error)
    return job


@router.get("/{job_id}/stream")
async def stream_progress(job_id: str):
    """SSE: agent adımlarını gerçek zamanlı yayınla."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job bulunamadı")

    q: asyncio.Queue = asyncio.Queue()
    register_queue(job_id, q)

    async def event_generator():
        try:
            while True:
                event = await asyncio.wait_for(q.get(), timeout=600)
                if event is None:  # sentinel — stream bitti
                    break
                yield f"data: {event.model_dump_json()}\n\n"
        except asyncio.TimeoutError:
            yield 'data: {"event": "error", "message": "Zaman aşımı"}\n\n'
        finally:
            unregister_queue(job_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("")
async def list_research():
    """Tüm işleri listele."""
    from services.crew_runner import _jobs
    return [
        {"id": j.id, "topic": j.topic, "status": j.status}
        for j in _jobs.values()
    ]
