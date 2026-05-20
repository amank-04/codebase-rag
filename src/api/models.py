from pydantic import BaseModel, Field


class RepoIngestRequest(BaseModel):
    target: str = Field(..., description="Git URL or local absolute path")


class ChatRequest(BaseModel):
    repo_name: str = Field(..., description="The internal name of the indexed repo")
    query: str = Field(..., description="The developer's question")


class RepoStatusResponse(BaseModel):
    name: str
    target: str
    status: str
