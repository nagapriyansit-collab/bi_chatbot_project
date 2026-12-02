"""FastAPI backend for the AI Business Intelligence Platform.

The chatbot uses a locally running Ollama model instead of Groq, so no
GROQ_API_KEY is required. By default Ollama is expected at
http://127.0.0.1:11434 and the model is mistral:latest.
"""

import io
import os
from typing import Optional

import pandas as pd
import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

APP_VERSION = "2.0.0"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral:latest")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "180"))
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# Bypass system proxy lookup for local loopback calls on Windows.
http_session = requests.Session()
http_session.trust_env = False

app = FastAPI(
    title="AI Business Intelligence API",
    description="FastAPI backend with a local Ollama-powered BI chatbot",
    version=APP_VERSION,
)

# Local development CORS. Restrict allow_origins to your frontend URL in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALIASES = {
    "product": "product_name",
    "item": "product_name",
    "productname": "product_name",
    "sales": "revenue",
    "total_sales": "revenue",
    "total_revenue": "revenue",
    "amount": "revenue",
    "quantity": "units_sold",
    "units": "units_sold",
    "date": "sale_date",
    "order_date": "sale_date",
    "transaction_date": "sale_date",
    "department": "category",
    "profit_amount": "profit",
    "total_profit": "profit",
    "cost_amount": "cost",
    "total_cost": "cost",
    "region_name": "region",
    "sales_region": "region",
}

# Temporary in-memory storage. Data is cleared when FastAPI restarts.
business_df: Optional[pd.DataFrame] = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    data_summary: str = Field(default="", max_length=20000)
    model: Optional[str] = Field(default=None, max_length=200)


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names and prepare common business fields."""
    data = data.copy()
    data.columns = (
        data.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[\s\-]+", "_", regex=True)
        .str.replace(r"[^a-z0-9_]", "", regex=True)
    )

    rename_map = {column: ALIASES[column] for column in data.columns if column in ALIASES}
    data = data.rename(columns=rename_map)

    if "revenue" not in data.columns:
        raise ValueError(
            "Dataset must contain a revenue, sales, total_sales or amount column."
        )

    defaults = {
        "product_name": "Unknown",
        "category": "Uncategorized",
        "region": "Unknown",
        "units_sold": 0,
    }
    for column, default in defaults.items():
        if column not in data.columns:
            data[column] = default

    for column in ["revenue", "profit", "cost", "units_sold", "unit_price", "discount_pct"]:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    data["revenue"] = data["revenue"].fillna(0)
    data["units_sold"] = data["units_sold"].fillna(0)

    if "sale_date" in data.columns:
        data["sale_date"] = pd.to_datetime(data["sale_date"], errors="coerce")
    else:
        data["sale_date"] = pd.NaT

    if "profit" not in data.columns and "cost" in data.columns:
        data["profit"] = data["revenue"] - data["cost"]
    if "cost" not in data.columns and "profit" in data.columns:
        data["cost"] = data["revenue"] - data["profit"]

    return data


def build_bi_prompt(question: str, data_summary: str) -> str:
    """Build a grounded Business Intelligence prompt from the active dataset summary."""
    return f"""You are an accurate Business Intelligence Analyst.
Answer the user's question using only the business data summary below.
Do not invent values, figures, products, categories, or trends.
If the summary does not contain enough information, clearly say what is missing.
Explain calculations and insights in beginner-friendly language.
When useful, show calculations step by step.

BUSINESS DATA SUMMARY:
{data_summary or "No business data summary was provided."}

USER QUESTION:
{question}
"""


def _discover_groq_model(api_key: str, exclude_model: str = "") -> Optional[str]:
    """Query Groq /models to pick an active text chat model if the default is retired."""
    try:
        resp = requests.get(
            GROQ_MODELS_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        if not resp.ok:
            return None
        items = resp.json().get("data") or []
        skip_tokens = ("whisper", "orpheus", "guard", "safeguard", "tts", "playai")
        candidates = [
            item.get("id", "")
            for item in items
            if item.get("id")
            and item.get("id") != exclude_model
            and not any(tok in item["id"].lower() for tok in skip_tokens)
        ]
        for preferred in ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen", "llama"):
            for cid in candidates:
                if preferred in cid.lower():
                    return cid
        return candidates[0] if candidates else None
    except requests.RequestException:
        return None


def _post_groq_chat(prompt: str, api_key: str, model: str) -> requests.Response:
    return requests.post(
        GROQ_API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        },
        timeout=60,
    )


def ask_groq(question: str, data_summary: str, api_key: str) -> tuple[str, str]:
    """Fallback to Groq Cloud API when local Ollama is unavailable."""
    prompt = build_bi_prompt(question, data_summary)
    target_model = GROQ_MODEL
    try:
        response = _post_groq_chat(prompt, api_key, target_model)
        if response.status_code == 404:
            fallback_model = _discover_groq_model(api_key, exclude_model=target_model)
            if fallback_model:
                target_model = fallback_model
                response = _post_groq_chat(prompt, api_key, target_model)

        if not response.ok:
            detail = f"HTTP {response.status_code} for {target_model}"
            try:
                err_msg = response.json().get("error", {}).get("message", "")
                if err_msg:
                    detail = err_msg
            except ValueError:
                pass
            raise HTTPException(status_code=502, detail=f"Groq API error: {detail}")

        payload = response.json()
        choices = payload.get("choices") or []
        answer = (choices[0].get("message", {}).get("content", "") if choices else "").strip()
        if not answer:
            raise RuntimeError("Groq returned an empty answer.")
        return answer, target_model
    except HTTPException:
        raise
    except requests.exceptions.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Groq API error: {exc}") from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


def ask_ollama(question: str, data_summary: str, model: Optional[str] = None) -> str:
    """Send the user's BI question and data summary to the local Ollama model."""
    target_model = (model or OLLAMA_MODEL).strip() or OLLAMA_MODEL
    prompt = build_bi_prompt(question, data_summary)

    try:
        response = http_session.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": target_model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0.2},
            },
            timeout=OLLAMA_TIMEOUT,
        )
        response.raise_for_status()
        payload = response.json()
        answer = payload.get("message", {}).get("content", "").strip()
        if not answer:
            raise RuntimeError("Ollama returned an empty answer.")
        return answer
    except requests.exceptions.ConnectionError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Cannot connect to Ollama. Make sure Ollama is running on this "
                "computer, then try again. You can test it with: ollama run "
                f"{target_model}"
            ),
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise HTTPException(
            status_code=504,
            detail=(
                "Ollama took too long to respond. Try a smaller model, or increase "
                "OLLAMA_TIMEOUT."
            ),
        ) from exc
    except requests.exceptions.HTTPError as exc:
        detail = "Ollama returned an error."
        try:
            error_message = response.json().get("error", "")
            if error_message:
                detail = error_message
        except (ValueError, AttributeError):
            pass
        if "not found" in detail.lower() or "pull" in detail.lower():
            detail = f"Model '{target_model}' is not available. Run: ollama pull {target_model}"
        raise HTTPException(status_code=502, detail=detail) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/")
def home():
    return {
        "message": "AI Business Intelligence API is running",
        "chatbot_provider": "Ollama (local)",
        "model": OLLAMA_MODEL,
        "docs": "/docs",
    }


@app.get("/ping")
def ping():
    """Lightweight liveness check with zero external dependencies."""
    return {"status": "ok", "version": APP_VERSION}


@app.get("/health")
def health():
    """Check the API and whether local Ollama or cloud Groq AI is available."""
    groq_configured = bool(os.getenv("GROQ_API_KEY", "").strip())
    try:
        ollama_response = http_session.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
        ollama_response.raise_for_status()
        models = [item.get("name", "") for item in ollama_response.json().get("models", [])]
        model_available = any(
            name == OLLAMA_MODEL or name.startswith(f"{OLLAMA_MODEL}:")
            for name in models
        )
        return {
            "status": "healthy",
            "ollama": "connected",
            "groq_configured": groq_configured,
            "ai_connected": True,
            "active_provider": "ollama",
            "model": OLLAMA_MODEL,
            "model_available": model_available,
            "available_models": models,
        }
    except requests.RequestException:
        if groq_configured:
            return {
                "status": "healthy",
                "ollama": "disconnected",
                "groq_configured": True,
                "ai_connected": True,
                "active_provider": "groq",
                "model": GROQ_MODEL,
                "model_available": True,
                "available_models": [],
                "message": "Using Groq cloud AI.",
            }
        return {
            "status": "healthy",
            "ollama": "disconnected",
            "groq_configured": False,
            "ai_connected": False,
            "active_provider": None,
            "model": OLLAMA_MODEL,
            "model_available": False,
            "available_models": [],
            "message": "Start local Ollama or set GROQ_API_KEY to enable the chatbot.",
        }


@app.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """Receive and process a CSV or Excel dataset."""
    global business_df
    filename = (file.filename or "").lower()
    content = await file.read()

    try:
        if filename.endswith(".csv"):
            raw_df = pd.read_csv(io.BytesIO(content))
        elif filename.endswith((".xlsx", ".xls")):
            raw_df = pd.read_excel(io.BytesIO(content))
        else:
            raise HTTPException(status_code=400, detail="Please upload a CSV or Excel file.")

        if raw_df.empty:
            raise HTTPException(status_code=400, detail="The uploaded dataset is empty.")

        business_df = prepare_data(raw_df)
        return {
            "message": "Dataset uploaded successfully",
            "filename": file.filename,
            "rows": int(len(business_df)),
            "columns": list(business_df.columns),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Dataset processing failed: {exc}") from exc


@app.get("/summary")
def get_summary():
    """Return summary statistics for the uploaded dataset."""
    if business_df is None:
        raise HTTPException(status_code=404, detail="Upload a dataset first.")

    summary = {
        "total_rows": int(len(business_df)),
        "total_revenue": float(business_df["revenue"].sum()),
        "total_units_sold": float(business_df["units_sold"].sum()),
        "average_revenue": float(business_df["revenue"].mean()),
    }
    if "profit" in business_df.columns:
        summary["total_profit"] = float(business_df["profit"].fillna(0).sum())
    return summary


@app.get("/data")
def get_data(limit: int = 100):
    """Return a limited number of rows from the uploaded dataset."""
    if business_df is None:
        raise HTTPException(status_code=404, detail="Upload a dataset first.")
    if limit < 1 or limit > 500:
        raise HTTPException(status_code=400, detail="Limit must be between 1 and 500.")

    safe_df = business_df.head(limit).copy()
    safe_df = safe_df.astype(object).where(pd.notna(safe_df), None)
    return {"returned_rows": len(safe_df), "data": safe_df.to_dict(orient="records")}


@app.post("/chat")
def chat_with_business_data(request: ChatRequest):
    """Answer a business question using local Ollama, falling back to Groq if configured."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    selected_model = (request.model or OLLAMA_MODEL).strip() or OLLAMA_MODEL
    try:
        answer = ask_ollama(question, request.data_summary, model=selected_model)
        return {"answer": answer, "model": selected_model, "provider": "ollama"}
    except HTTPException as exc:
        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        if exc.status_code == 503 and groq_key:
            answer, used_model = ask_groq(question, request.data_summary, groq_key)
            return {"answer": answer, "model": used_model, "provider": "groq"}
        raise
