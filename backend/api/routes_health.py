"""Health check endpoint."""

from fastapi import APIRouter

from backend.config import settings

router = APIRouter()


@router.get("/health")
def health_check():
    return {
        "status": "ok",
        "version": settings.version,
    }
