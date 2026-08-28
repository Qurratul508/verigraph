from fastapi import FastAPI
from pydantic import BaseModel, Field

from .pipeline import VeriGraph

app = FastAPI(title="VeriGraph", version="0.1.0")
system = VeriGraph()


class InvestigationRequest(BaseModel):
    claim: str = Field(min_length=8, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/investigate")
def investigate(request: InvestigationRequest):
    return system.investigate(request.claim, request.top_k).to_dict()

