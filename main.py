"""FastAPI backend for the AI Business Intelligence Platform.

Uses the Groq API (via the `groq` Python SDK) with GROQ_API_KEY from
environment variables. Designed to run as a Vercel Python serverless
function under `/api/*`.
"""

import io
import os
from typing import Any, Optional

import pandas as pd
from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from groq import APIConnectionError, APIStatusError, AuthenticationError, Groq, RateLimitError
from pydantic import BaseModel, Field

APP_VERSION = "3.0.0"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_MODEL = "openai/gpt-oss-20b"

app = FastAPI(
    title="AI Business Intelligence API",
    description="FastAPI backend with a Groq-powered BI chatbot",
    version=APP_VERSION,
)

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
        if "unit_price" in data.columns and "units_sold" in data.columns:
            data["revenue"] = (
                pd.to_numeric(data["unit_price"], errors="coerce").fillna(0)
                * pd.to_numeric(data["units_sold"], errors="coerce").fillna(0)
            )
        else:
            raise ValueError(
                "Dataset must contain a revenue, sales, total_sales, amount, or (unit_price + units_sold) column."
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
    if "profit" not in data.columns:
        data["profit"] = data["revenue"] * 0.25

    return data


def build_dataset_payload(df: pd.DataFrame, filename: str) -> dict[str, Any]:
    """Compute KPIs, chart series, summary text, and serializable rows."""
    total_revenue = float(df["revenue"].sum())
    total_profit = float(df["profit"].fillna(0).sum())
    total_units = float(df["units_sold"].sum())
    profit_margin = (total_profit / total_revenue * 100.0) if total_revenue else 0.0

    # Revenue by category
    cat_df = (
        df.groupby("category", dropna=False)["revenue"]
        .sum()
        .reset_index()
        .sort_values("revenue", ascending=False)
    )
    revenue_by_category = [
        {"category": str(row["category"]), "revenue": round(float(row["revenue"]), 2)}
        for _, row in cat_df.iterrows()
    ]

    # Sales trend over time (monthly if dates span > 45 days, else daily)
    valid_dates = df.dropna(subset=["sale_date"]).copy()
    sales_trend: list[dict[str, Any]] = []
    if not valid_dates.empty:
        span_days = (valid_dates["sale_date"].max() - valid_dates["sale_date"].min()).days
        if span_days > 45:
            valid_dates["period"] = valid_dates["sale_date"].dt.to_period("M").astype(str)
        else:
            valid_dates["period"] = valid_dates["sale_date"].dt.strftime("%Y-%m-%d")
        trend_df = (
            valid_dates.groupby("period")[["revenue", "profit"]]
            .sum()
            .reset_index()
            .sort_values("period")
        )
        sales_trend = [
            {
                "period": str(row["period"]),
                "revenue": round(float(row["revenue"]), 2),
                "profit": round(float(row["profit"]), 2),
            }
            for _, row in trend_df.iterrows()
        ]

    # Top products
    prod_df = (
        df.groupby("product_name", dropna=False)[["revenue", "profit", "units_sold"]]
        .sum()
        .reset_index()
        .sort_values("revenue", ascending=False)
        .head(10)
    )
    top_products_lines = [
        f"- {row['product_name']}: Revenue ${row['revenue']:,.2f}, Profit ${row['profit']:,.2f}, Units {int(row['units_sold']):,}"
        for _, row in prod_df.iterrows()
    ]
    cat_lines = [
        f"- {item['category']}: ${item['revenue']:,.2f}"
        for item in revenue_by_category
    ]

    data_summary = (
        f"Dataset: {filename} ({len(df)} rows)\n"
        f"Total Revenue: ${total_revenue:,.2f}\n"
        f"Total Profit: ${total_profit:,.2f}\n"
        f"Profit Margin: {profit_margin:.2f}%\n"
        f"Total Units Sold: {int(total_units):,}\n\n"
        f"Revenue by Category:\n" + "\n".join(cat_lines) + "\n\n"
        f"Top Products:\n" + "\n".join(top_products_lines)
    )

    export_df = df.copy()
    if "sale_date" in export_df.columns:
        export_df["sale_date"] = export_df["sale_date"].dt.strftime("%Y-%m-%d")
    export_df = export_df.astype(object).where(pd.notna(export_df), None)

    return {
        "message": "Dataset processed successfully",
        "filename": filename,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "kpis": {
            "total_revenue": round(total_revenue, 2),
            "total_profit": round(total_profit, 2),
            "units_sold": int(total_units),
            "profit_margin": round(profit_margin, 2),
        },
        "charts": {
            "revenue_by_category": revenue_by_category,
            "sales_trend": sales_trend,
        },
        "data_summary": data_summary,
        "data": export_df.head(500).to_dict(orient="records"),
    }


def build_bi_prompt(question: str, data_summary: str) -> str:
    """Build a grounded Business Intelligence prompt from the active dataset summary."""
    return f"""You are an accurate Business Intelligence Analyst.
Answer the user's question using only the business data summary below.
Do not invent values, figures, products, categories, or trends.
If the summary does not contain enough information, clearly say what is missing.
Explain calculations and insights in clear, executive-friendly language.
When useful, show calculations step by step.

BUSINESS DATA SUMMARY:
{data_summary or "No business data summary was provided."}

USER QUESTION:
{question}
"""


def ask_groq(question: str, data_summary: str, model: str) -> tuple[str, str]:
    """Send a BI question to Groq using the official groq Python SDK."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail=(
                "GROQ_API_KEY is not configured. Add GROQ_API_KEY in your Vercel "
                "Project Settings (Environment Variables) and redeploy."
            ),
        )

    client = Groq(api_key=api_key)
    prompt = build_bi_prompt(question, data_summary)

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful, accurate Business Intelligence Analyst.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=1024,
        )
        answer = (completion.choices[0].message.content or "").strip()
        if not answer:
            raise HTTPException(status_code=502, detail="Groq returned an empty response.")
        return answer, model
    except (RateLimitError, APIStatusError) as exc:
        if isinstance(exc, RateLimitError) or getattr(exc, "status_code", None) in (404, 429):
            if model != GROQ_FALLBACK_MODEL:
                return ask_groq(question, data_summary, GROQ_FALLBACK_MODEL)
        if isinstance(exc, RateLimitError):
            raise HTTPException(
                status_code=429,
                detail="Groq rate limit reached. Please wait a moment and try again.",
            ) from exc
        raise HTTPException(
            status_code=502,
            detail=f"Groq API error ({exc.status_code}): {exc.message}",
        ) from exc
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=401,
            detail="Invalid GROQ_API_KEY. Please verify your key in Vercel Environment Variables.",
        ) from exc
    except RateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="Groq rate limit reached. Please wait a moment and try again.",
        ) from exc
    except APIConnectionError as exc:
        raise HTTPException(
            status_code=502,
            detail="Could not connect to Groq API. Please try again.",
        ) from exc
    except APIStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Groq API error ({exc.status_code}): {exc.message}",
        ) from exc


router = APIRouter()


@router.get("/ping")
def ping():
    """Lightweight liveness check with zero external dependencies."""
    return {"status": "ok", "version": APP_VERSION}


@router.get("/health")
def health():
    """Check API health and whether GROQ_API_KEY is configured."""
    groq_configured = bool(os.environ.get("GROQ_API_KEY", "").strip())
    if groq_configured:
        return {
            "status": "ok",
            "groq_configured": True,
            "ai_connected": True,
            "active_provider": "groq",
            "model": GROQ_MODEL,
            "message": "Groq AI is ready.",
        }
    return {
        "status": "ok",
        "groq_configured": False,
        "ai_connected": False,
        "active_provider": None,
        "model": GROQ_MODEL,
        "message": "Set GROQ_API_KEY in environment variables to enable the AI chatbot.",
    }


@router.get("/sample")
def get_sample_dataset():
    """Return a built-in sample sales dataset for immediate exploration."""
    sample_rows = [
        {"sale_date": "2025-01-15", "product_name": "Enterprise Analytics Suite", "category": "Software", "region": "North America", "units_sold": 42, "revenue": 42000, "profit": 29400},
        {"sale_date": "2025-01-28", "product_name": "Cloud Data Warehouse", "category": "Cloud", "region": "Europe", "units_sold": 18, "revenue": 27000, "profit": 16200},
        {"sale_date": "2025-02-10", "product_name": "Smart POS Terminal", "category": "Hardware", "region": "North America", "units_sold": 65, "revenue": 19500, "profit": 6825},
        {"sale_date": "2025-02-22", "product_name": "BI Consulting Package", "category": "Services", "region": "Asia Pacific", "units_sold": 12, "revenue": 24000, "profit": 14400},
        {"sale_date": "2025-03-08", "product_name": "Enterprise Analytics Suite", "category": "Software", "region": "Europe", "units_sold": 55, "revenue": 55000, "profit": 38500},
        {"sale_date": "2025-03-19", "product_name": "Edge Sensor Kit", "category": "Hardware", "region": "North America", "units_sold": 110, "revenue": 16500, "profit": 5775},
        {"sale_date": "2025-04-05", "product_name": "Cloud Data Warehouse", "category": "Cloud", "region": "North America", "units_sold": 26, "revenue": 39000, "profit": 23400},
        {"sale_date": "2025-04-21", "product_name": "BI Consulting Package", "category": "Services", "region": "Europe", "units_sold": 15, "revenue": 30000, "profit": 18000},
        {"sale_date": "2025-05-11", "product_name": "Enterprise Analytics Suite", "category": "Software", "region": "Asia Pacific", "units_sold": 48, "revenue": 48000, "profit": 33600},
        {"sale_date": "2025-05-27", "product_name": "Smart POS Terminal", "category": "Hardware", "region": "Europe", "units_sold": 80, "revenue": 24000, "profit": 8400},
        {"sale_date": "2025-06-09", "product_name": "Cloud Data Warehouse", "category": "Cloud", "region": "Asia Pacific", "units_sold": 32, "revenue": 48000, "profit": 28800},
        {"sale_date": "2025-06-24", "product_name": "BI Consulting Package", "category": "Services", "region": "North America", "units_sold": 20, "revenue": 40000, "profit": 24000},
    ]
    df = prepare_data(pd.DataFrame(sample_rows))
    return build_dataset_payload(df, "sample_sales_data.csv")


@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """Receive and process a CSV or Excel dataset."""
    filename = (file.filename or "dataset.csv").lower()
    content = await file.read()

    try:
        if filename.endswith(".csv"):
            raw_df = pd.read_csv(io.BytesIO(content))
        elif filename.endswith((".xlsx", ".xls")):
            raw_df = pd.read_excel(io.BytesIO(content))
        else:
            raise HTTPException(status_code=400, detail="Please upload a CSV or Excel (.xlsx) file.")

        if raw_df.empty:
            raise HTTPException(status_code=400, detail="The uploaded dataset is empty.")

        df = prepare_data(raw_df)
        return build_dataset_payload(df, file.filename or "dataset.csv")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Dataset processing failed: {exc}") from exc


@router.post("/chat")
def chat_with_business_data(request: ChatRequest):
    """Answer a business question using Groq."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    selected_model = (request.model or GROQ_MODEL).strip() or GROQ_MODEL
    answer, used_model = ask_groq(question, request.data_summary, model=selected_model)
    return {"answer": answer, "model": used_model, "provider": "groq"}


app.include_router(router)
app.include_router(router, prefix="/api")
