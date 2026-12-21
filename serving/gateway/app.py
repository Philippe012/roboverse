"""OpenAI-compatible gateway in front of llama-server with admission control and metrics."""

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from serving.gateway.scheduler import Rejected, Scheduler, SchedulerConfig
from serving.gpu import Gpu

LLAMA_URL = os.environ.get("ROBOVERSE_LLAMA_URL", "http://127.0.0.1:8080")
DEFAULT_MAX_TOKENS = int(os.environ.get("ROBOVERSE_DEFAULT_MAX_TOKENS", "256"))
REQUEST_TIMEOUT_S = float(os.environ.get("ROBOVERSE_REQUEST_TIMEOUT_S", "120"))

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128)
REQUESTS = Counter("roboverse_requests_total", "Chat requests by outcome", ["outcome"])
LATENCY = Histogram("roboverse_request_seconds", "End-to-end request time", buckets=LATENCY_BUCKETS)
TTFT = Histogram("roboverse_ttft_seconds", "Time to first token", buckets=LATENCY_BUCKETS)
TOKENS = Counter("roboverse_completion_tokens_total", "Generated tokens")
ACTIVE = Gauge("roboverse_active_requests", "Requests holding a model slot")
QUEUED = Gauge("roboverse_queued_requests", "Requests waiting for a slot")


async def _post_json(client: httpx.AsyncClient, path: str, body: dict) -> dict:
    response = await client.post(path, json=body)
    response.raise_for_status()
    return response.json()


async def count_tokens(client: httpx.AsyncClient, body: dict) -> int:
    """Tokens in the templated prompt, including any tool definitions."""
    template = {key: body[key] for key in ("messages", "tools") if key in body}
    prompt = (await _post_json(client, "/apply-template", template))["prompt"]
    return len((await _post_json(client, "/tokenize", {"content": prompt}))["tokens"])


async def slot_layout(client: httpx.AsyncClient) -> tuple[int, int]:
    """Returns (slots, context tokens per slot) as llama-server was started."""
    props = (await client.get("/props")).raise_for_status().json()
    return props["total_slots"], props["default_generation_settings"]["n_ctx"]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    client = httpx.AsyncClient(
        base_url=LLAMA_URL, timeout=httpx.Timeout(REQUEST_TIMEOUT_S, connect=5)
    )
    gpu = Gpu()
    for _ in range(120):
        try:
            slots, context = await slot_layout(client)
            break
        except httpx.HTTPError:
            await asyncio.sleep(1)
    else:
        raise RuntimeError(f"llama-server at {LLAMA_URL} did not become ready")

    config = SchedulerConfig(
        max_concurrency=int(os.environ.get("ROBOVERSE_MAX_CONCURRENCY", slots)),
        max_queue=int(os.environ.get("ROBOVERSE_MAX_QUEUE", "16")),
        queue_timeout_s=float(os.environ.get("ROBOVERSE_QUEUE_TIMEOUT_S", "30")),
        slot_context_tokens=context,
        min_free_vram_mib=float(os.environ.get("ROBOVERSE_MIN_FREE_VRAM_MIB", "128")),
    )
    app.state.client = client
    app.state.gpu = gpu
    app.state.scheduler = Scheduler(config, gpu.free_vram_mib)
    yield
    await client.aclose()


app = FastAPI(title="Roboverse gateway", lifespan=lifespan)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "code": status}}, status_code=status)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    body = await request.json()
    client: httpx.AsyncClient = request.app.state.client
    scheduler: Scheduler = request.app.state.scheduler
    started = time.perf_counter()
    body["max_tokens"] = int(body.get("max_tokens") or DEFAULT_MAX_TOKENS)

    try:
        prompt_tokens = await count_tokens(client, body)
        slot = await scheduler.acquire(prompt_tokens + body["max_tokens"])
    except Rejected as rejected:
        REQUESTS.labels(outcome=f"rejected_{rejected.status}").inc()
        return _error(rejected.status, rejected.reason)
    except httpx.HTTPError as error:
        REQUESTS.labels(outcome="upstream_error").inc()
        return _error(502, f"llama-server: {error}")

    ACTIVE.set(scheduler.active)
    QUEUED.set(scheduler.queued)

    if not body.get("stream"):
        try:
            response = await client.post("/v1/chat/completions", json=body)
            data = response.json()
            TOKENS.inc(data.get("usage", {}).get("completion_tokens", 0))
            REQUESTS.labels(outcome="ok" if response.is_success else "upstream_error").inc()
            LATENCY.observe(time.perf_counter() - started)
            return JSONResponse(data, status_code=response.status_code)
        finally:
            await slot.release()
            ACTIVE.set(scheduler.active)

    body["stream_options"] = {"include_usage": True}

    async def events() -> AsyncIterator[bytes]:
        first_token = False
        outcome = "ok"
        try:
            async with client.stream("POST", "/v1/chat/completions", json=body) as upstream:
                if not upstream.is_success:
                    outcome = "upstream_error"
                async for line in upstream.aiter_lines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        chunk = json.loads(line[6:])
                        if not first_token and _has_content(chunk):
                            first_token = True
                            TTFT.observe(time.perf_counter() - started)
                        if usage := chunk.get("usage"):
                            TOKENS.inc(usage.get("completion_tokens", 0))
                    yield (line + "\n").encode()
        except httpx.HTTPError as error:
            outcome = "upstream_error"
            yield f"data: {json.dumps({'error': {'message': str(error)}})}\n\n".encode()
        except asyncio.CancelledError:
            outcome = "client_disconnected"
            raise
        finally:
            await slot.release()
            ACTIVE.set(scheduler.active)
            REQUESTS.labels(outcome=outcome).inc()
            LATENCY.observe(time.perf_counter() - started)

    return StreamingResponse(events(), media_type="text/event-stream")


def _has_content(chunk: dict) -> bool:
    """True once the model emits text, counting reasoning as the first token."""
    choices = chunk.get("choices") or [{}]
    delta = choices[0].get("delta", {})
    return bool(delta.get("content") or delta.get("reasoning_content"))


@app.get("/api/telemetry")
async def telemetry(request: Request) -> dict:
    sample = await asyncio.to_thread(request.app.state.gpu.sample)
    return {**sample.as_dict(), "scheduler": request.app.state.scheduler.snapshot()}


@app.get("/health")
async def health(request: Request) -> Response:
    try:
        (await request.app.state.client.get("/health")).raise_for_status()
    except httpx.HTTPError as error:
        return _error(503, f"llama-server unavailable: {error}")
    return JSONResponse({"status": "ok"})


@app.get("/metrics")
async def metrics(request: Request) -> Response:
    QUEUED.set(request.app.state.scheduler.queued)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
