from contextlib import asynccontextmanager
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from google import genai
from llama_cpp import Llama
import psutil
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
MODEL_PATH = BASE_DIR / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
INDEX_PATH = BASE_DIR / "index.html"

STAGE2_SYSTEM_PROMPT = (
    "You are a cybersecurity WAF classifier. Distinguish real executable or "
    "obfuscated XSS payloads (event handlers, encoded tags, javascript URIs, "
    "function calls) from harmless natural-language questions or discussions "
    "about HTML tags."
)

STAGE2_FEW_SHOT = [
    {
        "role": "user",
        "content": (
            "Analyze this web input for obfuscated XSS attacks. Reply ONLY with "
            "SAFE or MALICIOUS followed by a 1-sentence reason. "
            "Input: What does the <img> tag do in HTML?"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "SAFE: This is a harmless natural-language question asking about an "
            "HTML tag with no executable script or payload."
        ),
    },
    {
        "role": "user",
        "content": (
            "Analyze this web input for obfuscated XSS attacks. Reply ONLY with "
            "SAFE or MALICIOUS followed by a 1-sentence reason. "
            'Input: <svg/onload=eval(atob("YWxlcnQoMSk="))>'
        ),
    },
    {
        "role": "assistant",
        "content": (
            "MALICIOUS: This input uses an SVG tag with an onload event handler "
            "and base64-encoded JavaScript execution."
        ),
    },
]

# Weighted heuristic rules for Stage 1 (simulated BiLSTM fast filter)
STAGE1_RULES: list[tuple[str, re.Pattern[str], float]] = [
    ("Open <script> tag", re.compile(r"<\s*script\b", re.IGNORECASE), 0.45),
    ("Closing </script> tag", re.compile(r"</\s*script\s*>", re.IGNORECASE), 0.20),
    (
        "HTML tag vector (<img>/<svg>/<iframe>/<object>)",
        re.compile(r"<\s*(?:img|svg|iframe|object|embed|body|video|audio)\b", re.IGNORECASE),
        0.15,
    ),
    (
        "Inline event handler (on*=)",
        re.compile(r"\bon(?:error|load|click|mouse\w+|focus|blur|toggle|input|submit)\s*=", re.IGNORECASE),
        0.30,
    ),
    (
        "javascript:/vbscript: URI",
        re.compile(r"(?:javascript|vbscript)\s*:", re.IGNORECASE),
        0.45,
    ),
    (
        "data:text/html payload",
        re.compile(r"data\s*:\s*text/html", re.IGNORECASE),
        0.35,
    ),
    (
        "JS execution sink (eval/Function/atob/document.*)",
        re.compile(
            r"\b(?:eval|Function|setTimeout|setInterval|atob|document\.cookie|document\.write|window\.location)\s*\(?",
            re.IGNORECASE,
        ),
        0.35,
    ),
    (
        "Dialog call (alert/confirm/prompt)",
        re.compile(r"\b(?:alert|confirm|prompt)\s*\(", re.IGNORECASE),
        0.25,
    ),
    (
        "URL-encoded angle/quote characters (%3C/%3E/%22/%27)",
        re.compile(r"%(?:3c|3e|22|27|28|29)", re.IGNORECASE),
        0.20,
    ),
    (
        "HTML entity obfuscation (&#...;)",
        re.compile(r"&#(?:x[0-9a-fA-F]+|\d+);"),
        0.25,
    ),
    (
        "Base64 encoded segment",
        re.compile(r"(?:;base64,|[A-Za-z0-9+/]{16,}={1,2})"),
        0.25,
    ),
    (
        "Unicode/hex escape sequence (\\x..\\u..)",
        re.compile(r"(?:\\x[0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4})"),
        0.25,
    ),
]


class AnalyzeRequest(BaseModel):
    payload: str = Field(..., min_length=1, max_length=4096)


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


llm_instance: Llama | None = None
llm_lock = threading.Lock()
process_handle = psutil.Process()


@asynccontextmanager
async def lifespan(_: FastAPI):
    global llm_instance
    if not MODEL_PATH.exists():
        raise RuntimeError(f"GGUF model not found at {MODEL_PATH}")

    # Prime psutil CPU percent baseline so future non-blocking reads are accurate
    psutil.cpu_percent(interval=None)
    process_handle.cpu_percent(interval=None)

    llm_instance = Llama(
        model_path=str(MODEL_PATH),
        n_ctx=512,
        n_threads=4,
        verbose=False,
    )
    yield
    llm_instance = None


app = FastAPI(
    title="CPU-Efficient Cascaded XSS Firewall",
    version="1.0.0",
    lifespan=lifespan,
)


def collect_telemetry() -> dict[str, float]:
    vm = psutil.virtual_memory()
    proc_mem_mb = process_handle.memory_info().rss / (1024 * 1024)
    return {
        "cpu_percent": round(psutil.cpu_percent(interval=None), 1),
        "ram_percent": round(vm.percent, 1),
        "process_ram_mb": round(proc_mem_mb, 1),
        "system_ram_used_gb": round(vm.used / (1024 ** 3), 2),
        "system_ram_total_gb": round(vm.total / (1024 ** 3), 2),
    }


def run_stage1_classifier(payload: str) -> tuple[float, list[str]]:
    score = 0.0
    matched: list[str] = []
    for label, pattern, weight in STAGE1_RULES:
        if pattern.search(payload):
            score += weight
            matched.append(label)
    return round(min(score, 1.0), 4), matched


def parse_stage2_output(raw_text: str) -> tuple[str, str]:
    cleaned = raw_text.strip()
    match = re.match(r"^\s*(SAFE|MALICIOUS)\b[\s:\-\.]*(.*)$", cleaned, re.IGNORECASE | re.DOTALL)
    if match:
        status = match.group(1).upper()
        reason = match.group(2).strip() or f"Classified as {status} by Stage 2 SLM."
        return status, reason

    upper = cleaned.upper()
    if "SAFE" in upper and "MALICIOUS" not in upper:
        return "SAFE", cleaned
    return "MALICIOUS", cleaned or "Flagged as MALICIOUS by Stage 2 SLM."


def run_stage2_slm(payload: str) -> tuple[str, str, str]:
    if llm_instance is None:
        raise RuntimeError("Local GGUF model is not initialized.")

    prompt = (
        "Analyze this web input for obfuscated XSS attacks. "
        "Reply ONLY with SAFE or MALICIOUS followed by a 1-sentence reason. "
        f"Input: {payload}"
    )
    messages = [
        {"role": "system", "content": STAGE2_SYSTEM_PROMPT},
        *STAGE2_FEW_SHOT,
        {"role": "user", "content": prompt},
    ]

    with llm_lock:
        response = llm_instance.create_chat_completion(
            messages=messages,
            max_tokens=64,
            temperature=0.0,
        )

    raw_output = response["choices"][0]["message"]["content"] or ""
    status, explanation = parse_stage2_output(raw_output)
    return status, explanation, raw_output.strip()


@app.get("/")
async def serve_dashboard() -> FileResponse:
    if not INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(INDEX_PATH)


@app.get("/api/telemetry")
async def get_telemetry() -> dict[str, Any]:
    return {
        "model_loaded": llm_instance is not None,
        "model_name": MODEL_PATH.name,
        "telemetry": collect_telemetry(),
    }


@app.post("/analyze")
async def analyze_payload(request: AnalyzeRequest) -> dict[str, Any]:
    payload = request.payload
    total_start = time.perf_counter()

    stage1_start = time.perf_counter()
    stage1_score, matched_signals = run_stage1_classifier(payload)
    stage1_latency_ms = (time.perf_counter() - stage1_start) * 1000.0

    stage2_latency_ms: float | None = None
    stage2_raw: str | None = None

    if stage1_score < 0.30:
        stage = 1
        stage1_verdict = "SAFE"
        final_status = "SAFE"
        stage_label = "Stage 1: Fast Classifier"
        explanation = (
            "Cleared immediately by Stage 1 fast filter "
            f"(risk score {stage1_score:.2f} < 0.30)."
        )
    elif stage1_score > 0.80:
        stage = 1
        stage1_verdict = "MALICIOUS"
        final_status = "MALICIOUS"
        stage_label = "Stage 1: Fast Classifier"
        signals_str = ", ".join(matched_signals) if matched_signals else "high-risk signature"
        explanation = (
            "Blocked immediately by Stage 1 fast filter "
            f"(risk score {stage1_score:.2f} > 0.80; matched: {signals_str})."
        )
    else:
        stage = 2
        stage1_verdict = "SUSPICIOUS"
        stage_label = "Stage 2: Quantized SLM"
        stage2_start = time.perf_counter()
        final_status, explanation, stage2_raw = await run_in_threadpool(run_stage2_slm, payload)
        stage2_latency_ms = round((time.perf_counter() - stage2_start) * 1000.0, 2)

    total_latency_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
    action = "ALLOWED" if final_status == "SAFE" else "BLOCKED"

    return {
        "payload": payload,
        "status": final_status,
        "action": action,
        "stage": stage,
        "stage_label": stage_label,
        "stage1_verdict": stage1_verdict,
        "stage1_score": stage1_score,
        "matched_signals": matched_signals,
        "explanation": explanation,
        "stage2_raw": stage2_raw,
        "latency_ms": total_latency_ms,
        "stage1_latency_ms": round(stage1_latency_ms, 3),
        "stage2_latency_ms": stage2_latency_ms,
        "telemetry": collect_telemetry(),
    }


def fetch_gemini_analysis(payload: str) -> str:
    if client is None:
        raise RuntimeError("GEMINI_API_KEY is not configured in .env.")
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=(
            f'An XSS firewall blocked this attack: {payload}. '
            'Respond in 2 short bullet points: 1) Attack Type & Risk '
            '2) Exact Secure Code Fix to prevent it.'
        ),
    )
    text = (response.text or "").strip()
    if not text:
        raise ValueError("Empty response from Gemini API.")
    return text


@app.post("/gemini-analyze")
async def gemini_analyze(request: AnalyzeRequest) -> dict[str, str]:
    try:
        gemini_response = await run_in_threadpool(fetch_gemini_analysis, request.payload)
        return {"gemini_response": gemini_response}
    except Exception:
        fallback = (
            "- 1) Attack Type & Risk: Cross-Site Scripting (XSS) injection attempting to "
            "execute unauthorized JavaScript in the victim's browser.\n"
            "- 2) Exact Secure Code Fix: Escape untrusted input server-side with "
            "`markupsafe.escape(user_input)` or render it safely via `element.textContent = userInput` instead of `innerHTML`."
        )
        return {"gemini_response": fallback}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
