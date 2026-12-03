"""FastAPI service.

    uvicorn api:app --reload --port 8000        then open http://127.0.0.1:8000/docs

Set CB_API_KEY to require an `X-API-Key` header on the moderator endpoints
(queue, review, stats, purge). /predict stays open so it is easy to demo.
"""
import os
import secrets
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from src import db
from src.detector import Detector
from src.labels import LABELS
from src.preprocess import mask_pii
from src.service import ingest

API_KEY = os.getenv("CB_API_KEY")


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    app.state.detector = Detector()
    yield


app = FastAPI(
    title="Cyberbullying Detector",
    version="1.0.0",
    description="Flags harassment in English + Hinglish chat. It only flags: a human moderator decides.",
    lifespan=lifespan,
)


def get_detector(request: Request) -> Detector:
    return request.app.state.detector


def require_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    if API_KEY and not secrets.compare_digest(x_api_key or "", API_KEY):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")


class PredictIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class BatchIn(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=100)


class MessageIn(BaseModel):
    channel: str = Field(default="general", max_length=64)
    author: str = Field(default="anonymous", max_length=64, description="Pseudonymous alias, NOT a real name")
    text: str = Field(min_length=1, max_length=2000)


class ReviewIn(BaseModel):
    decision: Literal["confirm", "dismiss"]
    corrected_label: Optional[Literal["safe", "offensive", "bullying", "threat"]] = None


@app.get("/health")
def health(det: Detector = Depends(get_detector)):
    return {"status": "ok", "backend": det.backend_name, "labels": LABELS}


@app.post("/predict")
def predict(body: PredictIn, det: Detector = Depends(get_detector)):
    """Score one message. Nothing is stored."""
    return det.predict(mask_pii(body.text))


@app.post("/predict/batch")
def predict_batch(body: BatchIn, det: Detector = Depends(get_detector)):
    texts = [mask_pii(t)[:2000] for t in body.texts]
    return det.predict_batch(texts)


@app.post("/messages")
def post_message(body: MessageIn, det: Detector = Depends(get_detector)):
    """Score a chat message, store the MASKED text, and queue it for review if flagged."""
    return ingest(det, body.channel, body.author, body.text)


@app.get("/queue", dependencies=[Depends(require_key)])
def queue(limit: int = 50):
    return db.get_queue("pending", limit=min(max(limit, 1), 500))


@app.post("/queue/{message_id}/review", dependencies=[Depends(require_key)])
def review(message_id: int, body: ReviewIn):
    if not db.review(message_id, body.decision, body.corrected_label):
        raise HTTPException(status_code=404, detail="Message not found or already reviewed")
    return {"id": message_id, "status": "reviewed"}


@app.get("/stats", dependencies=[Depends(require_key)])
def stats():
    return db.stats()


@app.post("/admin/purge", dependencies=[Depends(require_key)])
def purge(days: int = 30):
    """Retention control: delete stored messages older than `days`."""
    return {"deleted": db.purge_older_than(days)}
