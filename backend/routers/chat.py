import os
import anthropic
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from services.crew_runner import get_job

router = APIRouter(prefix="/research", tags=["chat"])

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))


class ChatMessage(BaseModel):
    message: str


def build_system_prompt(job) -> str:
    r = job.result
    return f"""Sen bir felsefe ve epistemoloji asistanısın. Kullanıcı aşağıdaki araştırmayı yürüttü ve seninle tartışmak istiyor.

ARAŞTIRMA KONUSU: {job.topic}

--- ARAŞTIRMA RAPORU ---
{r.research_report}

--- BIAS ANALİZİ (Tarafsız Gözlemci) ---
{r.bias_analysis}

--- ENTEGRAL SENTEZ (4 Kadran) ---
{r.integral_synthesis}

Bu üç raporu tam olarak biliyorsun. Kullanıcının sorularını bu raporlara dayanarak yanıtla.
Raporlarda olmayan bir şey sorulursa dürüstçe belirt. Türkçe konuş."""


@router.post("/{job_id}/chat")
async def chat(job_id: str, body: ChatMessage):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job bulunamadı")
    if job.status != "completed" or not job.result:
        raise HTTPException(status_code=400, detail="Araştırma henüz tamamlanmadı")

    system = build_system_prompt(job)

    def generate():
        with client.messages.stream(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": body.message}],
        ) as stream:
            for text in stream.text_stream:
                yield f"data: {text}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
