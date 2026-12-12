import asyncio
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

logger = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_PREDICT_BYTES = 16 * 1024
INFERENCE_WORKERS = 2
MAX_WAITING = 16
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


def load_predictor(model: ModelName, directory: Path):
    # Import Torch and Transformers on the loader thread so the web server can bind immediately.
    from .predictors import LstmPredictor, RobertaPredictor, XgboostPredictor

    if model == "roberta":
        return RobertaPredictor(directory)
    if model == "lstm":
        return LstmPredictor(directory)
    gemma_dir = os.environ.get("EMBEDDINGGEMMA_DIR")
    return XgboostPredictor(
        directory, Path(gemma_dir).resolve() if gemma_dir else None, os.environ.get("HF_TOKEN")
    )


@asynccontextmanager
async def load_checkpoint(app: FastAPI):
    directories = {
        "roberta": Path(os.environ.get("ROBERTA_MODEL_DIR", "roberta_run")).resolve(),
        "lstm": Path(os.environ.get("LSTM_MODEL_DIR", "lstm_run")).resolve(),
        "xgboost": Path(os.environ.get("XGBOOST_MODEL_DIR", "xgboost")).resolve(),
    }
    loader = ThreadPoolExecutor(max_workers=1)
    app.state.inference = ThreadPoolExecutor(max_workers=INFERENCE_WORKERS)
    app.state.slots = asyncio.Semaphore(INFERENCE_WORKERS + MAX_WAITING)
    app.state.predictors = {}
    try:
        for model, directory in directories.items():
            if model == "xgboost" and not (os.environ.get("EMBEDDINGGEMMA_DIR") or os.environ.get("HF_TOKEN")):
                continue
            if model == "roberta" or directory.is_dir():
                app.state.predictors[model] = loader.submit(load_predictor, model, directory)
        yield
    finally:
        loader.shutdown(wait=False, cancel_futures=True)
        app.state.inference.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="Game Review Sentiment API", lifespan=load_checkpoint)
app.add_middleware(PredictBodyLimit)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


def get_predictor(model: ModelName, request: Request):
    future = request.app.state.predictors.get(model)
    if future is not None:
        if not future.done():
            raise HTTPException(503, detail={
                "code": "model_loading", "message": f"{model} is loading."
            }, headers={"Retry-After": "4"})
        try:
            return future.result()
        except Exception as error:
            logger.warning("%s failed to load: %s", model, type(error).__name__)
    raise HTTPException(503, detail={
        "code": "model_unavailable", "message": "This model is unavailable."
    })


@app.post("/predict", response_model=Prediction)
async def predict(review: Review, request: Request) -> Prediction:
    text = review.text.strip()
    if not text:
        detail = PredictionError(
            code="empty_review", message="Enter a game review."
        )
        raise HTTPException(status_code=422, detail=detail.model_dump(exclude_none=True))

    predictor = get_predictor(review.model, request)
    state = request.app.state
    if state.slots.locked():
        raise HTTPException(429, detail={
            "code": "queue_full", "message": "The prediction queue is full."
        }, headers={"Retry-After": "2"})

    # Bound queued work as well as active CPU jobs. Never block the event loop on inference.
    async with state.slots:
        return await asyncio.get_running_loop().run_in_executor(
            state.inference, run_prediction, predictor, review.model, text
        )


def run_prediction(predictor, model: ModelName, text: str) -> Prediction:
    from .predictors import ReviewTooLong

    try:
        scores = predictor.predict(text)
    except ReviewTooLong as error:
        unit = "words" if model == "lstm" else "tokens"
        detail = PredictionError(
            code="review_too_long",
            message=f"Shorten the review to at most {error.limit} {unit}.",
            tokens=error.count,
            max_tokens=error.limit,
        )
        raise HTTPException(422, detail=detail.model_dump(exclude_none=True)) from error
    return Prediction(
        model=model, label=max(scores, key=scores.__getitem__), scores=scores
    )
