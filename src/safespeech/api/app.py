"""FastAPI entrypoint for live Hindi moderation."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

from safespeech.config import SafeSpeechConfig
from safespeech.service import ModerationService
from safespeech.utils import get_logger

from .schemas import ModerateHindiRequest, ModerateHindiResponse

logger = get_logger("api")


def _build_service_from_env() -> ModerationService:
    classifier_path = os.getenv("SAFESPEECH_CLASSIFIER_PATH")
    mlm_path = os.getenv("SAFESPEECH_MLM_PATH")
    device = os.getenv("SAFESPEECH_DEVICE")

    if not classifier_path:
        raise RuntimeError("SAFESPEECH_CLASSIFIER_PATH is required")
    if not mlm_path:
        raise RuntimeError("SAFESPEECH_MLM_PATH is required")

    classifier_dir = Path(classifier_path)
    mlm_dir = Path(mlm_path)
    if not classifier_dir.exists():
        raise RuntimeError(f"classifier checkpoint not found: {classifier_dir}")
    if not mlm_dir.exists():
        raise RuntimeError(f"mlm checkpoint not found: {mlm_dir}")

    config = SafeSpeechConfig()
    return ModerationService.from_checkpoints(
        classifier_path=classifier_dir,
        mlm_path=mlm_dir,
        device=device,
        safespeech_config=config,
    )


def _to_response_model(result: dict) -> ModerateHindiResponse:
    """Build response model across Pydantic major versions."""
    if hasattr(ModerateHindiResponse, "model_validate"):
        return ModerateHindiResponse.model_validate(result)
    return ModerateHindiResponse.parse_obj(result)


def create_app(service: ModerationService | None = None) -> FastAPI:
    """Create FastAPI app for serving live moderation requests."""
    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        if service is not None:
            app.state.moderation_service = service
            logger.info("Using injected moderation service")
        else:
            app.state.moderation_service = _build_service_from_env()
            logger.info("Loaded moderation service from checkpoint paths")
        yield

    app = FastAPI(
        title="SafeSpeech Hindi Moderation API",
        version="1.0.0",
        lifespan=_lifespan,
    )

    def _get_service(request: Request) -> ModerationService:
        svc = getattr(request.app.state, "moderation_service", None)
        if svc is None:
            raise HTTPException(status_code=503, detail="service not initialized")
        return svc

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics(moderation_service: ModerationService = Depends(_get_service)) -> dict:
        return moderation_service.get_runtime_metrics()

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>SafeSpeech Hindi Moderation</title>
    <style>
      :root { --bg: #f4efe6; --ink: #1d1a14; --accent: #105f4b; --card: #fff8ec; }
      body { margin:0; font-family: ui-sans-serif, system-ui, sans-serif; background: linear-gradient(180deg, #f4efe6 0%, #eee3d1 100%); color: var(--ink); }
      .wrap { max-width: 900px; margin: 2rem auto; padding: 1.25rem; }
      .card { background: var(--card); border: 2px solid #d8c39f; border-radius: 14px; padding: 1rem; }
      textarea { width: 100%; min-height: 180px; border: 1px solid #b89a70; border-radius: 10px; padding: 0.8rem; font-size: 1rem; }
      button { margin-top: 0.8rem; padding: 0.7rem 1rem; border: 0; border-radius: 10px; background: var(--accent); color: #fff; font-weight: 700; cursor: pointer; }
      pre { white-space: pre-wrap; background: #f7f0e3; border-radius: 10px; padding: 0.8rem; }
    </style>
  </head>
  <body>
    <div class="wrap">
      <h1>SafeSpeech Hindi Moderation</h1>
      <div class="card">
        <textarea id="text" placeholder="यहां हिंदी टेक्स्ट डालें..."></textarea>
        <button onclick="runModeration()">Analyze</button>
        <h3>Result</h3>
        <pre id="result">No result yet.</pre>
      </div>
    </div>
    <script>
      async function runModeration() {
        const text = document.getElementById('text').value;
        const out = document.getElementById('result');
        out.textContent = 'Processing...';
        try {
          const res = await fetch('/v1/moderate-hindi', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({text})
          });
          const data = await res.json();
          out.textContent = JSON.stringify(data, null, 2);
        } catch (err) {
          out.textContent = `Error: ${err}`;
        }
      }
    </script>
  </body>
</html>
        """

    @app.post("/v1/moderate-hindi", response_model=ModerateHindiResponse)
    def moderate_hindi(
        payload: ModerateHindiRequest,
        moderation_service: ModerationService = Depends(_get_service),
    ) -> ModerateHindiResponse:
        started_at = perf_counter()
        try:
            result = moderation_service.moderate_hindi(payload.text)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        logger.info("request_complete route=/v1/moderate-hindi latency_ms=%.2f", (perf_counter() - started_at) * 1000.0)
        return _to_response_model(result)

    return app


app = create_app()
