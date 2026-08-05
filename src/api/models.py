from pydantic import BaseModel, Field


class RepoIngestRequest(BaseModel):
    target: str = Field(..., description="Git URL or local absolute path")
