"""FastAPI serverless endpoint for POST /api/upload using lightweight csv & openpyxl."""

import csv
import io

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

app = FastAPI()


def _parse_csv(raw_bytes: bytes) -> list[dict]:
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    return [dict(row) for row in reader]


def _parse_xlsx(raw_bytes: bytes) -> list[dict]:
    import openpyxl

    wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True, read_only=True)
    ws = wb.active
    rows_iter = ws.iter_rows(values_only=True)
    headers = next(rows_iter, None)
    if not headers:
        return []
    col_names = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(headers)]
    records = []
    for row in rows_iter:
        if all(v is None for v in row):
            continue
        records.append({col_names[i]: row[i] if i < len(row) else None for i in range(len(col_names))})
    wb.close()
    return records


@app.post("/api/upload")
@app.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    try:
        filename = (file.filename or "dataset.csv").lower()
        raw_bytes = await file.read()

        if filename.endswith(".csv"):
            rows = _parse_csv(raw_bytes)
        elif filename.endswith((".xlsx", ".xlsm")):
            rows = _parse_xlsx(raw_bytes)
        else:
            return JSONResponse(
                status_code=400,
                content={"detail": "Please upload a .csv or .xlsx file."},
            )

        if not rows:
            return JSONResponse(
                status_code=400,
                content={"detail": "The uploaded dataset is empty."},
            )

        return {
            "message": "Dataset uploaded successfully",
            "filename": file.filename,
            "rows": len(rows),
            "columns": list(rows[0].keys()),
            "data": rows[:500],
        }
    except BaseException as exc:
        return JSONResponse(
            status_code=500,
            content={"detail": f"{type(exc).__name__}: {exc}"},
        )
