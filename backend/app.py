import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .predictors import LstmPredictor, ReviewTooLong, RobertaPredictor, XgboostPredictor

logger = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_PREDICT_BYTES = 16 * 1024
ModelName = Literal["roberta", "lstm", "xgboost"]


class PredictBodyLimit:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/predict":
            await self.app(scope, receive, send)
            return

        detail = {
            "code": "request_too_large",
            "message": f"Request body exceeds {MAX_PREDICT_BYTES} bytes.",
            "max_bytes": MAX_PREDICT_BYTES,
        }
        try:
            length = int(Headers(scope=scope).get("content-length", "0"))
        except ValueError:
            length = -1
        if length < 0:
            response = JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)
            await response(scope, receive, send)
            return
        if length > MAX_PREDICT_BYTES:
            response = JSONResponse({"detail": detail}, status_code=413)
            await response(scope, receive, send)
            return

        # Count the actual bytes before FastAPI parses JSON, including chunked uploads.
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > MAX_PREDICT_BYTES:
                    raise HTTPException(status_code=413, detail=detail)
            return message

        await self.app(scope, limited_receive, send)


class Review(BaseModel):
    text: str
    model: ModelName = "roberta"


class Prediction(BaseModel):
    model: ModelName
    label: str
    scores: dict[str, float]


class PredictionError(BaseModel):
    code: str
    message: str
    tokens: int | None = None
    max_tokens: int | None = None


@asynccontextmanager
async def load_checkpoint(app: FastAPI):
    roberta_dir = Path(os.environ.get("ROBERTA_MODEL_DIR", "roberta_run")).resolve()
    lstm_dir = Path(os.environ.get("LSTM_MODEL_DIR", "lstm_run")).resolve()
    app.state.predictors = {"roberta": RobertaPredictor(roberta_dir)}
    if lstm_dir.is_dir():
        app.state.predictors["lstm"] = LstmPredictor(lstm_dir)

    app.state.xgboost = None
    xgboost_dir = Path(os.environ.get("XGBOOST_MODEL_DIR", "xgboost")).resolve()
    gemma_dir = os.environ.get("EMBEDDINGGEMMA_DIR")
    token = os.environ.get("HF_TOKEN")
    executor = ThreadPoolExecutor(max_workers=1)
    if xgboost_dir.is_dir() and (gemma_dir or token):
        app.state.xgboost = executor.submit(
            XgboostPredictor, xgboost_dir, Path(gemma_dir).resolve() if gemma_dir else None, token
        )
    try:
        yield
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="Game Review Sentiment API", lifespan=load_checkpoint)
app.add_middleware(PredictBodyLimit)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


def get_predictor(model: ModelName, request: Request):
    state = request.app.state
    if model == "xgboost" and state.xgboost is not None:
        if not state.xgboost.done():
            raise HTTPException(503, detail={
                "code": "model_loading", "message": "XGBoost is loading."
            })
        try:
            return state.xgboost.result()
        except Exception as error:
            logger.warning("XGBoost failed to load: %s", type(error).__name__)
    elif model in state.predictors:
        return state.predictors[model]
    raise HTTPException(503, detail={
        "code": "model_unavailable", "message": "This model is unavailable."
    })


@app.post("/predict", response_model=Prediction)
def predict(review: Review, request: Request) -> Prediction:
    text = review.text.strip()
    if not text:
        detail = PredictionError(
            code="empty_review", message="Enter a game review."
        )
        raise HTTPException(status_code=422, detail=detail.model_dump(exclude_none=True))

    predictor = get_predictor(review.model, request)
    try:
        scores = predictor.predict(text)
    except ReviewTooLong as error:
        unit = "words" if review.model == "lstm" else "tokens"
        detail = PredictionError(
            code="review_too_long",
            message=f"Shorten the review to at most {error.limit} {unit}.",
            tokens=error.count,
            max_tokens=error.limit,
        )
        raise HTTPException(422, detail=detail.model_dump(exclude_none=True)) from error
    return Prediction(
        model=review.model, label=max(scores, key=scores.__getitem__), scores=scores
    )
