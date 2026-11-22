
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
)
from fastapi.responses import JSONResponse

from api.config import get_settings
from api.logging_config import configure_logging
from api.predictor_service import PredictionService
from api.schemas import (
    MachineInput,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
)


settings = get_settings()
configure_logging(settings.log_level)

logger = logging.getLogger("predictguard.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("application_starting")

    app.state.predictor_service = PredictionService(
        settings
    )

    logger.info("application_ready")

    yield

    app.state.predictor_service = None
    logger.info("application_stopped")


app = FastAPI(
    title=settings.app_name,
    version="1.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_logging(
    request: Request,
    call_next,
):
    request_id = uuid.uuid4().hex
    request.state.request_id = request_id

    start = time.perf_counter()

    try:
        response = await call_next(request)
        status = response.status_code

    except Exception:
        status = 500
        logger.exception(
            "request_processing_failed"
        )
        raise

    finally:
        duration = round(
            (time.perf_counter() - start) * 1000,
            2,
        )

        logger.info(
            "request_completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": status,
                "duration_ms": duration,
            },
        )

    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(Exception)
async def unexpected_error_handler(
    request: Request,
    exc: Exception,
):
    logger.error(
        "unhandled_application_error",
        exc_info=(type(exc), exc, exc.__traceback__),
    )

    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "request_id": getattr(
                request.state,
                "request_id",
                None,
            ),
        },
    )


def get_service(request: Request) -> PredictionService:
    service = getattr(
        request.app.state,
        "predictor_service",
        None,
    )

    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not ready",
        )

    return service


@app.get("/")
def root():
    return {
        "application": settings.app_name,
        "status": "running",
        "documentation": "/docs",
    }


@app.get("/health")
def health():
    # Liveness: the web process is responding.
    return {"status": "healthy"}


@app.get("/ready")
def readiness(request: Request):
    # Readiness: model is loaded and available.
    service = get_service(request)

    return {
        "status": "ready",
        "model_loaded": True,
        "model_version": service.version,
        "model": service.model_name,
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    machine: MachineInput,
    request: Request,
):
    service = get_service(request)
    return service.predict_batch([machine])[0]


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
)
def predict_batch(
    batch: BatchPredictionRequest,
    request: Request,
):
    service = get_service(request)

    if len(batch.machines) > settings.max_batch_size:
        raise HTTPException(
            status_code=422,
            detail="Batch size exceeds configured limit",
        )

    predictions = service.predict_batch(
        batch.machines
    )

    return BatchPredictionResponse(
        predictions=predictions,
        total_machines=len(predictions),
        predicted_failures=sum(
            int(p.predicted_failure)
            for p in predictions
        ),
    )
