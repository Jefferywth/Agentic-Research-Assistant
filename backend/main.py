"""FastAPI application entry point."""

from fastapi import FastAPI

from backend.api.routes_health import router as health_router
from backend.api.routes_papers import router as papers_router
from backend.api.routes_research import router as research_router
from backend.api.routes_eval import router as eval_router
from backend.config import settings
from backend.logging_config import setup_logging

setup_logging()

app = FastAPI(
    title="Agentic Research Assistant",
    description="An agentic LLM system for scientific literature review",
    version=settings.version,
)

app.include_router(health_router)
app.include_router(papers_router)
app.include_router(research_router)
app.include_router(eval_router)


@app.get("/")
def root():
    return {
        "app": "Agentic Research Assistant",
        "version": settings.version,
        "docs": "/docs",
    }
