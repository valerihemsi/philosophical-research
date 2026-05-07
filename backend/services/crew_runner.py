import asyncio
import threading

from crewai import LLM

from models import Job, JobStatus, ProgressEvent, ResearchResult

_jobs: dict[str, Job] = {}
_queues: dict[str, asyncio.Queue] = {}


def get_job(job_id: str) -> Job | None:
    return _jobs.get(job_id)


def create_job(topic: str) -> Job:
    job = Job(topic=topic)
    _jobs[job.id] = job
    return job


def register_queue(job_id: str, q: asyncio.Queue) -> None:
    _queues[job_id] = q


def unregister_queue(job_id: str) -> None:
    _queues.pop(job_id, None)


def _emit(job_id: str, event: ProgressEvent, loop: asyncio.AbstractEventLoop) -> None:
    q = _queues.get(job_id)
    if q:
        asyncio.run_coroutine_threadsafe(q.put(event), loop)


def _close(job_id: str, loop: asyncio.AbstractEventLoop) -> None:
    q = _queues.get(job_id)
    if q:
        asyncio.run_coroutine_threadsafe(q.put(None), loop)


TASK_LABELS = [
    ("research_task",      "Araştırmacı",        1),
    ("bias_analysis_task", "Tarafsız Gözlemci",  2),
    ("synthesis_task",     "Entegral Sentezci",  3),
]


def run_crew_in_thread(job_id: str, topic: str, loop: asyncio.AbstractEventLoop) -> None:
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from crew.crew import build_crew

    job = _jobs[job_id]
    job.status = JobStatus.running

    completed_tasks = [0]  # mutable counter for closure

    def task_callback(task_output):
        idx = completed_tasks[0]
        if idx < len(TASK_LABELS):
            _, label, step = TASK_LABELS[idx]
            _emit(job_id, ProgressEvent(
                job_id=job_id,
                event="agent_done",
                agent=label,
                message=f"{label} tamamlandı.",
                step=step,
            ), loop)
        completed_tasks[0] += 1

    # step_callback: her LLM adımında tetiklenir — agent başlangıcını burada yakalarız
    seen_agents: set = set()

    def step_callback(step_output):
        if not hasattr(step_output, "agent") and not hasattr(step_output, "thought"):
            return
        idx = completed_tasks[0]
        if idx < len(TASK_LABELS) and idx not in seen_agents:
            seen_agents.add(idx)
            _, label, step = TASK_LABELS[idx]
            _emit(job_id, ProgressEvent(
                job_id=job_id,
                event="agent_start",
                agent=label,
                message=f"{label} çalışmaya başladı...",
                step=step,
            ), loop)

    llm = LLM(model="anthropic/claude-sonnet-4-6")
    ResearchCrew = build_crew(llm)

    try:
        crew_instance = ResearchCrew().crew()
        crew_instance.task_callback = task_callback
        crew_instance.step_callback = step_callback

        crew_instance.kickoff(inputs={"topic": topic})

        job.result = ResearchResult(
            research_report=_read_output("research_report.md"),
            bias_analysis=_read_output("bias_analysis.md"),
            integral_synthesis=_read_output("integral_synthesis.md"),
        )
        job.status = JobStatus.completed

        _emit(job_id, ProgressEvent(
            job_id=job_id,
            event="crew_done",
            message="Araştırma tamamlandı.",
            step=3,
        ), loop)

    except Exception as e:
        job.status = JobStatus.failed
        job.error = str(e)
        _emit(job_id, ProgressEvent(
            job_id=job_id,
            event="error",
            message=f"Hata: {e}",
            step=0,
        ), loop)
    finally:
        _close(job_id, loop)


def _read_output(filename: str) -> str:
    try:
        with open(filename, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def start_crew_background(job_id: str, topic: str, loop: asyncio.AbstractEventLoop) -> None:
    t = threading.Thread(
        target=run_crew_in_thread,
        args=(job_id, topic, loop),
        daemon=True,
    )
    t.start()
