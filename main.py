import io
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="AI Business Intelligence API",
    description="Backend for the Business Intelligence Platform",
    version="1.0.0",
)

# CORS is useful if a browser-based frontend calls this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this to your frontend domain when deployed.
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

# Temporary in-memory storage.
# Data is cleared when the API server restarts.
business_df: Optional[pd.DataFrame] = None


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    """Clean column names and prepare business data."""

    data.columns = (
        data.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[\s\-]+", "_", regex=True)
        .str.replace(r"[^a-z0-9_]", "", regex=True)
    )

    data = data.rename(
        columns={
            column: ALIASES[column]
            for column in data.columns
            if column in ALIASES
        }
    )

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

    numeric_columns = [
        "revenue",
        "profit",
        "cost",
        "units_sold",
        "unit_price",
        "discount_pct",
    ]

    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    data["revenue"] = data["revenue"].fillna(0)
    data["units_sold"] = data["units_sold"].fillna(0)

    if "sale_date" in data.columns:
        data["sale_date"] = pd.to_datetime(
            data["sale_date"], errors="coerce"
        )
    else:
        data["sale_date"] = pd.NaT

    if "profit" not in data.columns and "cost" in data.columns:
        data["profit"] = data["revenue"] - data["cost"]

    if "cost" not in data.columns and "profit" in data.columns:
        data["cost"] = data["revenue"] - data["profit"]

    return data


@app.get("/")
def home():
    return {
        "message": "AI Business Intelligence API is running",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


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
            raise HTTPException(
                status_code=400,
                detail="Please upload a CSV or Excel file.",
            )

        if raw_df.empty:
            raise HTTPException(
                status_code=400,
                detail="The uploaded dataset is empty.",
            )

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
        raise HTTPException(
            status_code=400,
            detail=f"Dataset processing failed: {exc}",
        )


@app.get("/summary")
def get_summary():
    """Return business summary statistics."""

    if business_df is None:
        raise HTTPException(
            status_code=404,
            detail="Upload a dataset first.",
        )

    summary = {
        "total_rows": int(len(business_df)),
        "total_revenue": float(business_df["revenue"].sum()),
        "total_units_sold": float(business_df["units_sold"].sum()),
        "average_revenue": float(business_df["revenue"].mean()),
    }

    if "profit" in business_df.columns:
        summary["total_profit"] = float(
            business_df["profit"].fillna(0).sum()
        )

    return summary


@app.get("/data")
def get_data(limit: int = 100):
    """Return a limited number of processed dataset rows."""

    if business_df is None:
        raise HTTPException(
            status_code=404,
            detail="Upload a dataset first.",
        )

    if limit < 1 or limit > 500:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 500.",
        )

    safe_df = business_df.head(limit).copy()
    safe_df = safe_df.astype(object).where(pd.notna(safe_df), None)

    return {
        "returned_rows": len(safe_df),
        "data": safe_df.to_dict(orient="records"),
    }