import io
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Business Intelligence API",
    description="Backend API for the Streamlit Business Intelligence Platform",
    version="1.0.0",
)

# Allow your local Streamlit frontend to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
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

# Simple in-memory storage for local development.
# Uploaded data is cleared when the API server restarts.
business_df: Optional[pd.DataFrame] = None


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    data.columns = (
        data.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[\s\-]+", "_", regex=True)
        .str.replace(r"[^a-z0-9_]", "", regex=True)
    )
    data = data.rename(
        columns={column: ALIASES[column] for column in data.columns if column in ALIASES}
    )

    if "revenue" not in data.columns:
        raise ValueError("Dataset must contain a revenue/sales/amount column.")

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


@app.get("/")
def home():
     return {"message": "Business Intelligence API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    global business_df

    filename = (file.filename or "").lower()
    content = await file.read()

    try:
        if filename.endswith(".csv"):
            raw_df = pd.read_csv(io.BytesIO(content))
        elif filename.endswith((".xlsx", ".xls")):
            raw_df = pd.read_excel(io.BytesIO(content))
        else:
            raise HTTPException(
                status_code=400,
                detail="Upload a CSV or Excel file (.csv, .xlsx, .xls).",
            )

        if raw_df.empty:
            raise HTTPException(status_code=400, detail="The uploaded dataset is empty.")

        business_df = prepare_data(raw_df)

        return {
            "message": "Dataset uploaded and processed successfully",
            "filename": file.filename,
            "rows": int(len(business_df)),
            "columns": list(business_df.columns),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Dataset processing failed: {exc}")


@app.get("/summary")
def get_summary():
    if business_df is None:
        raise HTTPException(status_code=404, detail="Upload a dataset first using POST /upload.")

    result = {
        "total_rows": int(len(business_df)),
        "total_revenue": float(business_df["revenue"].sum()),
        "total_units_sold": float(business_df["units_sold"].sum()),
        "average_revenue": float(business_df["revenue"].mean()),
    }

    if "profit" in business_df.columns:
        result["total_profit"] = float(business_df["profit"].fillna(0).sum())

    return result


@app.get("/data")
def get_data(limit: int = 20):
    if business_df is None:
        raise HTTPException(status_code=404, detail="Upload a dataset first using POST /upload.")
    if limit < 1 or limit > 500:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 500.")

    safe_df = business_df.head(limit).copy()
    safe_df = safe_df.astype(object).where(pd.notna(safe_df), None)
    return {
        "returned_rows": len(safe_df),
        "data": safe_df.to_dict(orient="records"),
    }
