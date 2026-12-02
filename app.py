import hashlib
import io
import os
import subprocess
import sys
import time
from html import escape
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import streamlit as st


# --------------------------------------------------
# 1. PAGE CONFIGURATION & DESIGN SYSTEM
# --------------------------------------------------

st.set_page_config(
    page_title="BI Intelligence Suite",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = 60
CHAT_TIMEOUT = 185

PALETTE = [
    "#1D4ED8",  # Royal Blue
    "#0EA5E9",  # Sky Blue
    "#0D9488",  # Teal
    "#6366F1",  # Indigo
    "#F59E0B",  # Amber
    "#64748B",  # Slate
    "#EC4899",  # Rose
    "#8B5CF6",  # Violet
]


def inject_custom_css() -> None:
    """Apply executive corporate styling across Streamlit components."""
    st.html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        /* Main container spacing - clear fixed Streamlit top bar */
        [data-testid="stAppViewContainer"] .main .block-container,
        .block-container {
            padding-top: 4.25rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }

        /* Sidebar refinement */
        [data-testid="stSidebar"] {
            border-right: 1px solid #E2E8F0;
        }

        [data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem;
        }

        /* Executive Hero Header */
        .bi-hero {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #1E3A8A 100%);
            border-radius: 14px;
            padding: 1.5rem 1.85rem;
            margin-top: 0.25rem;
            margin-bottom: 1.25rem;
            color: #F8FAFC;
            box-shadow: 0 4px 20px rgba(15, 23, 42, 0.12);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
        }

        .bi-hero-title {
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0;
            color: #FFFFFF;
            line-height: 1.25;
        }

        .bi-hero-sub {
            font-size: 0.9rem;
            color: #CBD5E1;
            margin: 0.3rem 0 0 0;
            font-weight: 400;
        }

        .bi-badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            align-items: center;
        }

        .bi-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.35rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.01em;
            backdrop-filter: blur(6px);
        }

        .bi-pill-ok {
            background: rgba(16, 185, 129, 0.16);
            color: #A7F3D0;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }

        .bi-pill-warn {
            background: rgba(245, 158, 11, 0.16);
            color: #FDE68A;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }

        .bi-pill-err {
            background: rgba(239, 68, 68, 0.16);
            color: #FECACA;
            border: 1px solid rgba(239, 68, 68, 0.35);
        }

        .bi-pill-neutral {
            background: rgba(255, 255, 255, 0.1);
            color: #E2E8F0;
            border: 1px solid rgba(255, 255, 255, 0.18);
        }

        .bi-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            display: inline-block;
        }

        .bi-dot-ok { background-color: #10B981; }
        .bi-dot-warn { background-color: #F59E0B; }
        .bi-dot-err { background-color: #EF4444; }

        /* Metric cards */
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            transition: border-color 0.18s ease, box-shadow 0.18s ease;
        }

        [data-testid="stMetric"]:hover {
            border-color: #CBD5E1;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
        }

        [data-testid="stMetricLabel"] {
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B !important;
        }

        [data-testid="stMetricValue"] {
            font-size: 1.55rem !important;
            font-weight: 700 !important;
            color: #0F172A !important;
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.02em;
        }

        /* Chart & content containers */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border-color: #E2E8F0 !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        /* Section labels inside cards */
        .bi-card-title {
            font-size: 0.98rem;
            font-weight: 600;
            color: #0F172A;
            margin: 0 0 0.15rem 0;
        }

        .bi-card-subtitle {
            font-size: 0.8rem;
            color: #64748B;
            margin: 0 0 0.5rem 0;
        }

        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0;
        }

        .stTabs [data-baseweb="tab"] {
            height: 44px;
            padding: 0 1.1rem;
            font-weight: 600;
            font-size: 0.9rem;
            color: #64748B;
            border-radius: 8px 8px 0 0;
        }

        .stTabs [aria-selected="true"] {
            color: #1D4ED8 !important;
            background-color: rgba(29, 78, 216, 0.05);
        }

        /* Onboarding cards */
        .bi-feature-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.25rem 1.3rem;
            height: 100%;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        .bi-feature-icon {
            width: 36px;
            height: 36px;
            border-radius: 9px;
            background: #EFF6FF;
            color: #1D4ED8;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 1.1rem;
            margin-bottom: 0.75rem;
        }

        .bi-feature-title {
            font-size: 0.98rem;
            font-weight: 600;
            color: #0F172A;
            margin: 0 0 0.35rem 0;
        }

        .bi-feature-desc {
            font-size: 0.85rem;
            color: #475569;
            margin: 0;
            line-height: 1.5;
        }

        /* Sidebar section headers */
        .bi-sidebar-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            margin: 0.75rem 0 0.4rem 0;
        }

        /* Button polish */
        .stButton > button, .stDownloadButton > button {
            border-radius: 8px;
            font-weight: 600;
            font-size: 0.85rem;
        }

        /* Hide default Streamlit footer */
        footer {visibility: hidden;}
        </style>
        """
    )


inject_custom_css()


# --------------------------------------------------
# 2. DATA COLUMN ALIASES & PREPROCESSING
# --------------------------------------------------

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


def load_data(uploaded_file) -> pd.DataFrame:
    """Read and clean CSV or Excel business data."""
    if uploaded_file.name.lower().endswith(".csv"):
        data = pd.read_csv(uploaded_file)
    else:
        data = pd.read_excel(uploaded_file)

    data.columns = (
        data.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[\s\-]+", "_", regex=True)
        .str.replace(r"[^a-z0-9_]", "", regex=True)
    )

    rename_map = {
        column: ALIASES[column]
        for column in data.columns
        if column in ALIASES
    }
    data = data.rename(columns=rename_map)

    if "revenue" not in data.columns:
        raise ValueError(
            "Your dataset must contain a revenue, sales, total_sales or amount column."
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
        "revenue", "profit", "cost", "units_sold",
        "unit_price", "discount_pct",
    ]
    for column in numeric_columns:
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


def generate_sample_csv_bytes() -> bytes:
    """Create a realistic sample retail/B2B dataset for instant exploration."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", "2025-12-31", freq="3D")
    catalog = [
        ("Cloud Analytics Suite", "Software", 1450, 0.68),
        ("Enterprise CRM License", "Software", 1180, 0.72),
        ("AI Data Connector", "Software", 820, 0.65),
        ("Workstation Pro 16", "Hardware", 1950, 0.34),
        ("Edge Gateway Router", "Hardware", 640, 0.41),
        ("Smart POS Terminal", "Hardware", 520, 0.38),
        ("Implementation Sprint", "Services", 2400, 0.54),
        ("Executive BI Advisory", "Services", 1750, 0.61),
        ("Managed Support Tier", "Support", 900, 0.58),
        ("24/7 SLA Add-on", "Support", 610, 0.63),
    ]
    regions = ["North America", "Europe", "Asia Pacific", "Latin America"]
    region_weights = [0.38, 0.28, 0.22, 0.12]

    rows = []
    for date in dates:
        for _ in range(int(rng.integers(2, 5))):
            product, category, base_price, margin = catalog[int(rng.integers(0, len(catalog)))]
            region = rng.choice(regions, p=region_weights)
            units = int(rng.integers(1, 14))
            seasonality = 1.0 + 0.18 * np.sin((date.month - 1) / 12 * 2 * np.pi)
            revenue = round(base_price * units * seasonality * float(rng.uniform(0.85, 1.15)), 2)
            cost = round(revenue * (1.0 - margin * float(rng.uniform(0.92, 1.05))), 2)
            profit = round(revenue - cost, 2)
            rows.append(
                {
                    "sale_date": date.strftime("%Y-%m-%d"),
                    "product_name": product,
                    "category": category,
                    "region": region,
                    "units_sold": units,
                    "revenue": revenue,
                    "cost": cost,
                    "profit": profit,
                }
            )

    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


# --------------------------------------------------
# 3. BACKEND HELPERS & SESSION STATE
# --------------------------------------------------

@st.cache_resource
def get_http_session() -> requests.Session:
    """Shared HTTP session bypassing Windows proxy lookup with safe GET retries."""
    session = requests.Session()
    session.trust_env = False
    retry_policy = Retry(
        total=2,
        connect=2,
        read=1,
        backoff_factor=0.25,
        status_forcelist=(502, 503, 504),
        allowed_methods=frozenset({"GET"}),
    )
    adapter = HTTPAdapter(max_retries=retry_policy, pool_connections=10, pool_maxsize=10)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def _is_backend_reachable(session: requests.Session) -> bool:
    """Fast check for whether FastAPI responds to /ping or /health."""
    for path in ("/ping", "/health"):
        try:
            resp = session.get(f"{API_URL}{path}", timeout=1.5)
            if resp.ok:
                return True
        except requests.RequestException:
            continue
    return False


def _get_secret(key: str) -> str:
    """Safely read a config value from environment variables or Streamlit secrets."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        return str(st.secrets.get(key, "")).strip()
    except Exception:
        return ""


def _discover_groq_model_direct(api_key: str, exclude_model: str = "") -> str:
    """Query Groq /models to find an active chat model if the default is unavailable."""
    try:
        resp = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        if not resp.ok:
            return ""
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
        return candidates[0] if candidates else ""
    except requests.RequestException:
        return ""


def call_groq_direct(question: str, data_summary: str, api_key: str, model_name: str = "") -> str:
    """Direct Groq fallback when FastAPI cannot reach local Ollama (e.g. Streamlit Cloud)."""
    target_model = (model_name or _get_secret("GROQ_MODEL") or "openai/gpt-oss-120b").strip()
    prompt = f"""You are an accurate Business Intelligence Analyst.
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
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": target_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=60,
    )
    if resp.status_code == 404:
        fallback_model = _discover_groq_model_direct(api_key, exclude_model=target_model)
        if fallback_model:
            payload["model"] = fallback_model
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=60,
            )
    if not resp.ok:
        detail = f"HTTP {resp.status_code}"
        try:
            err_msg = resp.json().get("error", {}).get("message", "")
            if err_msg:
                detail = err_msg
        except ValueError:
            pass
        raise RuntimeError(f"Groq API error: {detail}")

    choices = resp.json().get("choices") or []
    answer = (choices[0].get("message", {}).get("content", "") if choices else "").strip()
    return answer or "Groq returned an empty response."


@st.cache_resource
def ensure_local_backend_running() -> bool:
    """Auto-start local FastAPI backend if API_URL targets localhost and isn't up."""
    session = get_http_session()
    if _is_backend_reachable(session):
        return True

    parsed = urlparse(API_URL)
    if parsed.hostname not in {"127.0.0.1", "localhost"}:
        return False

    project_dir = os.path.dirname(os.path.abspath(__file__))
    if not os.path.exists(os.path.join(project_dir, "main.py")):
        return False

    venv_python = os.path.join(project_dir, "venv", "Scripts", "python.exe")
    python_exe = venv_python if os.path.exists(venv_python) else sys.executable
    port = str(parsed.port or 8000)

    proc_env = os.environ.copy()
    for secret_name in ("GROQ_API_KEY", "GROQ_MODEL", "OLLAMA_MODEL", "OLLAMA_BASE_URL"):
        secret_val = _get_secret(secret_name)
        if secret_val:
            proc_env[secret_name] = secret_val

    creationflags = 0
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
        )

    try:
        subprocess.Popen(
            [
                python_exe,
                "-m",
                "uvicorn",
                "main:app",
                "--host",
                "127.0.0.1",
                "--port",
                port,
            ],
            cwd=project_dir,
            env=proc_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    except OSError:
        return False

    for _ in range(12):
        time.sleep(0.5)
        if _is_backend_reachable(session):
            return True
    return False


@st.cache_data(ttl=5, show_spinner=False)
def get_backend_health() -> dict:
    """Query FastAPI health endpoint with fallback to /ping and Groq secret detection."""
    ensure_local_backend_running()
    session = get_http_session()
    has_groq_secret = bool(_get_secret("GROQ_API_KEY"))
    groq_model = _get_secret("GROQ_MODEL") or "openai/gpt-oss-120b"

    try:
        resp = session.get(f"{API_URL}/health", timeout=6)
        if resp.ok:
            data = resp.json()
            ollama_ok = data.get("ollama") == "connected"
            groq_ok = bool(data.get("groq_configured", False)) or has_groq_secret
            ai_ok = ollama_ok or groq_ok
            provider = "ollama" if ollama_ok else ("groq" if groq_ok else None)
            model = data.get("model", "mistral:latest") if ollama_ok else (
                groq_model if provider == "groq" else data.get("model", "mistral:latest")
            )
            return {
                "api_ok": True,
                "ollama_connected": ollama_ok,
                "groq_connected": groq_ok,
                "ai_connected": ai_ok,
                "active_provider": provider,
                "model": model,
                "model_available": bool(data.get("model_available", False)) or groq_ok,
                "available_models": data.get("available_models", []),
                "message": data.get("message", ""),
            }
    except requests.RequestException:
        pass

    if _is_backend_reachable(session):
        return {
            "api_ok": True,
            "ollama_connected": False,
            "groq_connected": has_groq_secret,
            "ai_connected": has_groq_secret,
            "active_provider": "groq" if has_groq_secret else None,
            "model": groq_model if has_groq_secret else "mistral:latest",
            "model_available": has_groq_secret,
            "available_models": [],
            "message": "FastAPI connected.",
        }

    return {
        "api_ok": False,
        "ollama_connected": False,
        "groq_connected": has_groq_secret,
        "ai_connected": has_groq_secret,
        "active_provider": "groq" if has_groq_secret else None,
        "model": groq_model if has_groq_secret else "mistral:latest",
        "model_available": False,
        "available_models": [],
    }


def upload_to_backend(filename: str, file_bytes: bytes, mime_type: str) -> None:
    """Upload dataset bytes to FastAPI once per unique file hash."""
    st.session_state["last_upload_payload"] = (filename, file_bytes, mime_type)
    file_signature = hashlib.sha256(file_bytes).hexdigest()
    if st.session_state["api_uploaded_signature"] == file_signature:
        return

    ensure_local_backend_running()
    session = get_http_session()
    try:
        with st.spinner("Syncing dataset with FastAPI backend..."):
            response = session.post(
                f"{API_URL}/upload",
                files={"file": (filename, file_bytes, mime_type)},
                timeout=REQUEST_TIMEOUT,
            )
        if response.ok:
            result = response.json()
            st.session_state["api_uploaded_signature"] = file_signature
            st.session_state["backend_rows"] = result.get("rows")
            st.session_state["backend_sync_error"] = None
        else:
            st.session_state["backend_sync_error"] = f"Backend upload failed: {response.text}"
    except requests.exceptions.ConnectionError:
        st.session_state["backend_sync_error"] = (
            "FastAPI backend offline. Dashboard works locally; click Retry Sync once FastAPI is ready."
        )
    except requests.exceptions.Timeout:
        st.session_state["backend_sync_error"] = "FastAPI upload timed out. Click Retry Sync to try again."


def apply_chart_theme(fig: go.Figure, height: int = 360, show_legend: bool = False) -> go.Figure:
    """Apply consistent corporate Plotly styling."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            color="#334155",
            size=12,
        ),
        margin=dict(l=12, r=12, t=18, b=12),
        showlegend=show_legend,
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#0F172A",
            font=dict(color="#F8FAFC", size=12),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="#E2E8F0",
        tickfont=dict(color="#64748B", size=11),
        title_font=dict(color="#475569", size=12),
    )
    fig.update_yaxes(
        gridcolor="#F1F5F9",
        zerolinecolor="#E2E8F0",
        tickfont=dict(color="#64748B", size=11),
        title_font=dict(color="#475569", size=12),
    )
    return fig


DEFAULT_STATE = {
    "business_data": None,
    "dataset_name": None,
    "local_file_signature": None,
    "api_uploaded_signature": None,
    "backend_rows": None,
    "backend_sync_error": None,
    "last_upload_payload": None,
    "chat_history": [],
    "pending_prompt": None,
}
for key, default_val in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default_val


# --------------------------------------------------
# 4. SIDEBAR: DATA MANAGEMENT & FILTERS
# --------------------------------------------------

health = get_backend_health()

with st.sidebar:
    st.markdown("### 📊 BI Control Center")
    st.caption("Upload data, slice KPIs, and query your AI analyst.")

    st.markdown('<div class="bi-sidebar-label">Data Source</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload Business Dataset (CSV or Excel)",
        type=["csv", "xlsx"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        try:
            file_bytes = uploaded_file.getvalue()
            file_signature = hashlib.sha256(file_bytes).hexdigest()

            if st.session_state["local_file_signature"] != file_signature:
                uploaded_file.seek(0)
                df_new = load_data(uploaded_file)
                st.session_state["business_data"] = df_new
                st.session_state["dataset_name"] = uploaded_file.name
                st.session_state["local_file_signature"] = file_signature
                st.session_state["api_uploaded_signature"] = None
                st.session_state["chat_history"] = []

            upload_to_backend(
                uploaded_file.name,
                file_bytes,
                uploaded_file.type or "application/octet-stream",
            )
        except Exception as exc:
            st.error(f"Dataset error: {exc}")
            st.stop()

    if st.session_state["business_data"] is not None:
        dataset_label = st.session_state["dataset_name"] or "Active Dataset"
        rows_count = len(st.session_state["business_data"])
        st.success(f"**{dataset_label}** ({rows_count:,} rows)")

        if st.session_state["backend_sync_error"]:
            st.warning(st.session_state["backend_sync_error"])
            if st.button("Retry Backend Sync", width="stretch"):
                st.cache_resource.clear()
                st.cache_data.clear()
                payload = st.session_state.get("last_upload_payload")
                if payload is not None:
                    upload_to_backend(*payload)
                elif st.session_state["business_data"] is not None:
                    fallback_bytes = st.session_state["business_data"].to_csv(index=False).encode("utf-8")
                    upload_to_backend(
                        st.session_state["dataset_name"] or "business_data.csv",
                        fallback_bytes,
                        "text/csv",
                    )
                st.rerun()
        elif st.session_state["backend_rows"] is not None:
            st.caption(f"Backend synced: {st.session_state['backend_rows']:,} rows")

        if st.button("Reset / Clear Dataset", width="stretch"):
            for k in [
                "business_data",
                "dataset_name",
                "local_file_signature",
                "api_uploaded_signature",
                "backend_rows",
                "backend_sync_error",
                "last_upload_payload",
                "chat_history",
                "pending_prompt",
            ]:
                st.session_state[k] = DEFAULT_STATE[k]
            st.rerun()

    df = st.session_state["business_data"]

    # Sidebar Filters (when data is loaded)
    filtered_df = None
    if df is not None and not df.empty:
        st.markdown('<div class="bi-sidebar-label">Dashboard Filters</div>', unsafe_allow_html=True)

        categories = sorted(df["category"].dropna().astype(str).unique())
        selected_categories = st.multiselect(
            "Category",
            categories,
            default=categories,
        )

        cat_filtered = df[df["category"].astype(str).isin(selected_categories)]
        regions = sorted(cat_filtered["region"].dropna().astype(str).unique())
        selected_regions = st.multiselect(
            "Region",
            regions,
            default=regions,
        )

        filtered_df = cat_filtered[cat_filtered["region"].astype(str).isin(selected_regions)]

        valid_dates = filtered_df["sale_date"].dropna()
        if not valid_dates.empty:
            min_date = valid_dates.min().date()
            max_date = valid_dates.max().date()
            if min_date < max_date:
                date_range = st.date_input(
                    "Date Range",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date,
                )
                if isinstance(date_range, tuple) and len(date_range) == 2:
                    start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
                    filtered_df = filtered_df[
                        (filtered_df["sale_date"] >= start_dt)
                        & (filtered_df["sale_date"] <= end_dt)
                    ]

        st.caption(f"Active scope: **{len(filtered_df):,}** of **{len(df):,}** records")

    # System Diagnostics
    active_model = health.get("model") or "mistral:latest"
    available_models = health.get("available_models") or []

    st.markdown('<div class="bi-sidebar-label">System Health</div>', unsafe_allow_html=True)
    with st.container(border=True):
        api_status_text = "Connected" if health["api_ok"] else "Offline"
        api_icon = "🟢" if health["api_ok"] else "🔴"
        st.markdown(f"{api_icon} **FastAPI:** {api_status_text}")
        if health["api_ok"]:
            if health["ollama_connected"]:
                if available_models:
                    default_idx = (
                        available_models.index(active_model)
                        if active_model in available_models
                        else 0
                    )
                    if len(available_models) > 1:
                        active_model = st.selectbox(
                            "Ollama Model",
                            available_models,
                            index=default_idx,
                        )
                    else:
                        active_model = available_models[0]
                    st.markdown(f"🟢 **Ollama:** `{active_model}` ready")
                else:
                    model_note = (
                        f"`{active_model}` ready"
                        if health["model_available"]
                        else f"`{active_model}` not pulled"
                    )
                    st.markdown(f"🟢 **Ollama:** {model_note}")
            elif health.get("active_provider") == "groq":
                st.markdown(f"🟢 **Groq Cloud:** `{active_model}` ready")
            else:
                st.markdown("🟡 **AI:** Offline")
                st.caption("Start Ollama locally or add `GROQ_API_KEY` in Secrets.")
        else:
            st.caption(f"Endpoint: `{API_URL}`")
        if st.button("Refresh Connection", width="stretch"):
            ensure_local_backend_running.clear()
            get_backend_health.clear()
            st.rerun()


# --------------------------------------------------
# 5. EXECUTIVE HERO BANNER
# --------------------------------------------------

if health["api_ok"]:
    api_pill = '<span class="bi-pill bi-pill-ok"><span class="bi-dot bi-dot-ok"></span>API Online</span>'
else:
    api_pill = '<span class="bi-pill bi-pill-err"><span class="bi-dot bi-dot-err"></span>API Offline</span>'

if health["api_ok"] and health.get("ai_connected"):
    provider_tag = "Groq" if health.get("active_provider") == "groq" else "AI"
    model_label = escape(active_model)
    ai_pill = f'<span class="bi-pill bi-pill-ok"><span class="bi-dot bi-dot-ok"></span>{provider_tag}: {model_label}</span>'
elif health["api_ok"]:
    ai_pill = '<span class="bi-pill bi-pill-warn"><span class="bi-dot bi-dot-warn"></span>AI Offline</span>'
else:
    ai_pill = '<span class="bi-pill bi-pill-neutral">Local Mode</span>'

dataset_pill = ""
if st.session_state["dataset_name"]:
    safe_name = escape(st.session_state["dataset_name"])
    dataset_pill = f'<span class="bi-pill bi-pill-neutral">📁 {safe_name}</span>'

badges_html = "".join(p for p in (dataset_pill, api_pill, ai_pill) if p)

st.html(
    f"""
    <div class="bi-hero">
        <div>
            <h1 class="bi-hero-title">AI Business Intelligence Platform</h1>
            <p class="bi-hero-sub">Executive Revenue Analytics &bull; Interactive Performance Slice &bull; Local AI Analyst</p>
        </div>
        <div class="bi-badge-row">{badges_html}</div>
    </div>
    """
)


# --------------------------------------------------
# 6. ONBOARDING STATE (NO DATA UPLOADED)
# --------------------------------------------------

if df is None:
    col_intro, col_cta = st.columns([2.2, 1], vertical_alignment="center")
    with col_intro:
        st.subheader("Get Started with Your Business Data")
        st.write(
            "Upload a CSV or Excel file from the sidebar, or load the built-in sample enterprise dataset to explore interactive KPIs, visual trends, and AI-powered insights."
        )
    with col_cta:
        if st.button("✨ Load Sample Enterprise Dataset", type="primary", width="stretch"):
            sample_bytes = generate_sample_csv_bytes()
            sample_name = "sample_enterprise_sales.csv"
            sample_sig = hashlib.sha256(sample_bytes).hexdigest()
            buf = io.BytesIO(sample_bytes)
            buf.name = sample_name
            df_sample = load_data(buf)
            st.session_state["business_data"] = df_sample
            st.session_state["dataset_name"] = sample_name
            st.session_state["local_file_signature"] = sample_sig
            st.session_state["api_uploaded_signature"] = None
            st.session_state["chat_history"] = []
            upload_to_backend(sample_name, sample_bytes, "text/csv")
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3)
    with f1:
        st.html(
            """
            <div class="bi-feature-card">
                <div class="bi-feature-icon">📈</div>
                <div class="bi-feature-title">Executive KPI &amp; Visuals</div>
                <p class="bi-feature-desc">Automatic revenue, profit margin, unit volume, category breakdown, regional share, and monthly trend sparklines.</p>
            </div>
            """
        )
    with f2:
        st.html(
            """
            <div class="bi-feature-card">
                <div class="bi-feature-icon">🔎</div>
                <div class="bi-feature-title">Dynamic Slice &amp; Dice</div>
                <p class="bi-feature-desc">Filter across categories, regions, and date windows in real time, then export cleaned subsets as CSV.</p>
            </div>
            """
        )
    with f3:
        st.html(
            """
            <div class="bi-feature-card">
                <div class="bi-feature-icon">🤖</div>
                <div class="bi-feature-title">Grounded AI Analyst</div>
                <p class="bi-feature-desc">Ask plain-English questions about your filtered performance via FastAPI and your local Ollama LLM.</p>
            </div>
            """
        )

    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("Supported Columns & Automatic Aliases", expanded=False):
        st.markdown(
            """
            Your file only requires a **revenue** column (or alias). All other columns are automatically normalized or defaulted:

            | Standard Field | Accepted Column Aliases |
            | :--- | :--- |
            | `revenue` *(required)* | `revenue`, `sales`, `total_sales`, `total_revenue`, `amount` |
            | `product_name` | `product_name`, `product`, `item`, `productname` |
            | `category` | `category`, `department` |
            | `region` | `region`, `region_name`, `sales_region` |
            | `units_sold` | `units_sold`, `quantity`, `units` |
            | `sale_date` | `sale_date`, `date`, `order_date`, `transaction_date` |
            | `profit` / `cost` | `profit`, `profit_amount`, `total_profit`, `cost`, `cost_amount`, `total_cost` |
            """
        )
    st.stop()

if df.empty:
    st.error("The uploaded dataset contains no rows.")
    st.stop()

if filtered_df is None or filtered_df.empty:
    st.warning("No records match the currently selected filters. Adjust your filters in the sidebar.")
    st.stop()


# --------------------------------------------------
# 7. PRECOMPUTED METRICS & AGGREGATIONS
# --------------------------------------------------

total_dataset_revenue = float(df["revenue"].sum())
total_revenue = float(filtered_df["revenue"].sum())
total_units = float(filtered_df["units_sold"].sum())
average_revenue = float(filtered_df["revenue"].mean())
has_profit = "profit" in filtered_df.columns
total_profit = float(filtered_df["profit"].fillna(0).sum()) if has_profit else 0.0
profit_margin = (total_profit / total_revenue * 100.0) if (has_profit and total_revenue > 0) else 0.0

is_filtered = len(filtered_df) != len(df)
revenue_share_delta = (
    f"{(total_revenue / total_dataset_revenue * 100):.1f}% of total"
    if (is_filtered and total_dataset_revenue > 0)
    else "All records"
)

category_revenue = (
    filtered_df.groupby("category", as_index=False)["revenue"]
    .sum()
    .sort_values("revenue", ascending=False)
)

region_revenue = (
    filtered_df.groupby("region", as_index=False)["revenue"]
    .sum()
    .sort_values("revenue", ascending=False)
)

product_revenue = (
    filtered_df.groupby("product_name", as_index=False)["revenue"]
    .sum()
    .sort_values("revenue", ascending=False)
    .head(10)
)

dated_df = filtered_df.dropna(subset=["sale_date"]).copy()
if not dated_df.empty:
    dated_df["month"] = pd.to_datetime(dated_df["sale_date"].dt.strftime("%Y-%m-01"))
    trend_df = (
        dated_df.groupby("month", as_index=False)["revenue"]
        .sum()
        .rename(columns={"month": "sale_date"})
        .sort_values("sale_date")
    )
    revenue_sparkline = trend_df["revenue"].tolist() if len(trend_df) > 1 else None


# --------------------------------------------------
# 8. MAIN WORKSPACE TABS
# --------------------------------------------------

tab_dashboard, tab_assistant, tab_explorer = st.tabs(
    ["📊 Executive Dashboard", "🤖 AI Business Analyst", "📋 Data Explorer"]
)


# --- TAB 1: EXECUTIVE DASHBOARD ---
with tab_dashboard:
    kpi_cols = st.columns(5 if has_profit else 4)

    with kpi_cols[0]:
        st.metric(
            label="Filtered Revenue",
            value=f"{total_revenue:,.2f}",
            delta=revenue_share_delta,
            delta_color="off",
            border=True,
            chart_data=revenue_sparkline,
            chart_type="area",
        )

    idx = 1
    if has_profit:
        with kpi_cols[idx]:
            st.metric(
                label="Total Profit",
                value=f"{total_profit:,.2f}",
                delta=f"{profit_margin:.1f}% margin",
                delta_color="normal" if total_profit >= 0 else "inverse",
                border=True,
            )
        idx += 1

    with kpi_cols[idx]:
        st.metric(
            label="Units Sold",
            value=f"{total_units:,.0f}",
            delta=f"{(total_units / len(filtered_df)):,.1f} / order",
            delta_color="off",
            border=True,
        )

    with kpi_cols[idx + 1]:
        st.metric(
            label="Avg Transaction",
            value=f"{average_revenue:,.2f}",
            border=True,
        )

    with kpi_cols[idx + 2]:
        st.metric(
            label="Active Records",
            value=f"{len(filtered_df):,}",
            delta=f"of {len(df):,} total",
            delta_color="off",
            border=True,
        )

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    # Row 1: Category & Region Charts
    row1_left, row1_right = st.columns([1.2, 1])

    with row1_left:
        with st.container(border=True):
            st.markdown('<p class="bi-card-title">Revenue by Category</p>', unsafe_allow_html=True)
            st.markdown('<p class="bi-card-subtitle">Total filtered revenue segmented by business category</p>', unsafe_allow_html=True)

            fig_category = px.bar(
                category_revenue,
                x="category",
                y="revenue",
                color="category",
                color_discrete_sequence=PALETTE,
                text_auto=".2s",
                labels={"category": "", "revenue": "Revenue"},
            )
            fig_category.update_traces(
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>Revenue: %{y:,.2f}<extra></extra>",
            )
            apply_chart_theme(fig_category, height=340, show_legend=False)
            st.plotly_chart(fig_category, width="stretch", config={"displayModeBar": False})

    with row1_right:
        with st.container(border=True):
            st.markdown('<p class="bi-card-title">Revenue Share by Region</p>', unsafe_allow_html=True)
            st.markdown('<p class="bi-card-subtitle">Proportional contribution across geographic markets</p>', unsafe_allow_html=True)

            fig_region = px.pie(
                region_revenue,
                names="region",
                values="revenue",
                hole=0.56,
                color_discrete_sequence=PALETTE,
            )
            fig_region.update_traces(
                textposition="inside",
                textinfo="percent",
                hovertemplate="<b>%{label}</b><br>Revenue: %{value:,.2f}<br>Share: %{percent}<extra></extra>",
            )
            apply_chart_theme(fig_region, height=340, show_legend=True)
            fig_region.update_layout(
                legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5),
                annotations=[
                    dict(
                        text=f"<b>{total_revenue:,.0f}</b><br><span style='font-size:11px;color:#64748B'>Total</span>",
                        x=0.5,
                        y=0.5,
                        font_size=14,
                        showarrow=False,
                    )
                ],
            )
            st.plotly_chart(fig_region, width="stretch", config={"displayModeBar": False})

    # Row 2: Monthly Trend & Top 10 Products
    row2_left, row2_right = st.columns([1.2, 1])

    with row2_left:
        with st.container(border=True):
            st.markdown('<p class="bi-card-title">Monthly Revenue Trend</p>', unsafe_allow_html=True)
            st.markdown('<p class="bi-card-subtitle">Time-series revenue trajectory across active period</p>', unsafe_allow_html=True)

            if not trend_df.empty:
                fig_trend = px.area(
                    trend_df,
                    x="sale_date",
                    y="revenue",
                    markers=True,
                    labels={"sale_date": "", "revenue": "Revenue"},
                )
                fig_trend.update_traces(
                    line=dict(color="#1D4ED8", width=2.5),
                    fillcolor="rgba(29, 78, 216, 0.10)",
                    marker=dict(size=6, color="#1D4ED8"),
                    hovertemplate="<b>%{x|%b %Y}</b><br>Revenue: %{y:,.2f}<extra></extra>",
                )
                apply_chart_theme(fig_trend, height=350, show_legend=False)
                st.plotly_chart(fig_trend, width="stretch", config={"displayModeBar": False})
            else:
                st.info("Include a valid `date` or `sale_date` column to visualize monthly revenue trends.")

    with row2_right:
        with st.container(border=True):
            st.markdown('<p class="bi-card-title">Top 10 Products by Revenue</p>', unsafe_allow_html=True)
            st.markdown('<p class="bi-card-subtitle">Highest-grossing offerings in the current filter scope</p>', unsafe_allow_html=True)

            fig_products = px.bar(
                product_revenue,
                x="revenue",
                y="product_name",
                orientation="h",
                text_auto=".2s",
                labels={"revenue": "Revenue", "product_name": ""},
            )
            fig_products.update_traces(
                marker_color="#2563EB",
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>Revenue: %{x:,.2f}<extra></extra>",
            )
            apply_chart_theme(fig_products, height=350, show_legend=False)
            fig_products.update_yaxes(categoryorder="total ascending", showgrid=False)
            fig_products.update_xaxes(showgrid=True, gridcolor="#F1F5F9")
            st.plotly_chart(fig_products, width="stretch", config={"displayModeBar": False})


# --- TAB 2: AI BUSINESS ANALYST ---
with tab_assistant:
    header_left, header_right = st.columns([3, 1], vertical_alignment="center")
    with header_left:
        st.markdown("#### AI Business Intelligence Analyst")
        provider_label = "Groq Cloud" if health.get("active_provider") == "groq" else "local Ollama"
        st.caption(
            f"Powered by FastAPI & {provider_label} (`{active_model}`) "
            f"&bull; Grounded in **{len(filtered_df):,}** active filtered records"
        )
    with header_right:
        if st.button("Clear Conversation", width="stretch"):
            st.session_state["chat_history"] = []
            st.session_state["pending_prompt"] = None
            st.rerun()

    # Quick-start prompt chips
    st.markdown('<p class="bi-card-subtitle">Suggested executive prompts:</p>', unsafe_allow_html=True)
    starter_prompts = [
        "Summarize overall revenue and profit performance",
        "Which category and region drive the most revenue?",
        "What are our top 3 products and how concentrated is revenue?",
        "Analyze the monthly revenue trend and highlight peaks",
    ]
    chip_cols = st.columns(len(starter_prompts))
    for i, prompt_text in enumerate(starter_prompts):
        if chip_cols[i].button(prompt_text, key=f"starter_{i}", width="stretch"):
            st.session_state["pending_prompt"] = prompt_text

    chat_box = st.container(height=420, border=True)
    with chat_box:
        if not st.session_state["chat_history"]:
            st.info(
                "Ask a question below or click one of the suggested prompts above to analyze your current filtered business data."
            )
        for message in st.session_state["chat_history"]:
            avatar = "👤" if message["role"] == "user" else "📊"
            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])

    typed_question = st.chat_input("Ask a question about your filtered business data...")
    question = typed_question or st.session_state.pop("pending_prompt", None)

    if question:
        st.session_state["chat_history"].append({"role": "user", "content": question})
        with chat_box:
            with st.chat_message("user", avatar="👤"):
                st.markdown(question)

        summary_parts = [
            f"Number of filtered records: {len(filtered_df)}",
            f"Total filtered revenue: {total_revenue:,.2f}",
            f"Total filtered units sold: {total_units:,.0f}",
            f"Average transaction revenue: {average_revenue:,.2f}",
            "",
            "Revenue by category:",
            category_revenue.to_string(index=False),
            "",
            "Revenue by region:",
            region_revenue.to_string(index=False),
            "",
            "Top products by revenue:",
            product_revenue.to_string(index=False),
        ]

        if has_profit:
            summary_parts.extend(
                [
                    "",
                    f"Total filtered profit: {total_profit:,.2f}",
                    f"Profit margin (%): {profit_margin:.2f}%",
                ]
            )

        if not trend_df.empty:
            summary_parts.extend(
                [
                    "",
                    "Monthly revenue trend:",
                    trend_df.to_string(index=False),
                ]
            )

        data_summary = "\n".join(summary_parts)

        with chat_box:
            with st.chat_message("assistant", avatar="📊"):
                with st.spinner("Analyzing business metrics with AI..."):
                    groq_key = _get_secret("GROQ_API_KEY")
                    try:
                        ensure_local_backend_running()
                        response = get_http_session().post(
                            f"{API_URL}/chat",
                            json={
                                "question": question,
                                "data_summary": data_summary,
                                "model": active_model,
                            },
                            timeout=CHAT_TIMEOUT,
                        )
                        if response.ok:
                            answer = response.json().get(
                                "answer", "The AI returned an empty response."
                            )
                        elif response.status_code in (502, 503) and groq_key:
                            try:
                                answer = call_groq_direct(question, data_summary, groq_key)
                            except RuntimeError as exc:
                                answer = str(exc)
                        elif response.status_code == 503:
                            answer = (
                                "No AI provider is connected. Start local Ollama "
                                "(`ollama run mistral:latest`) on your PC, or add `GROQ_API_KEY` "
                                "in Streamlit Cloud Secrets (**Manage app -> Settings -> Secrets**)."
                            )
                        else:
                            try:
                                detail = response.json().get("detail", response.text)
                            except ValueError:
                                detail = response.text
                            answer = f"Chatbot request failed: {detail}"
                    except requests.exceptions.ConnectionError:
                        if groq_key:
                            try:
                                answer = call_groq_direct(question, data_summary, groq_key)
                            except (requests.RequestException, RuntimeError) as exc:
                                answer = f"Groq API request failed: {exc}"
                        else:
                            answer = "Cannot connect to FastAPI. Make sure the backend is running."
                    except requests.exceptions.Timeout:
                        answer = "The chatbot request timed out. Please try again."
                    except requests.exceptions.RequestException as exc:
                        answer = f"Could not contact the chatbot service: {exc}"

                st.markdown(answer)

        st.session_state["chat_history"].append({"role": "assistant", "content": answer})


# --- TAB 3: DATA EXPLORER ---
with tab_explorer:
    search_query = st.text_input(
        "Search records",
        placeholder="Filter by product, category, or region...",
    )

    display_df = filtered_df
    if search_query.strip():
        q = search_query.strip().lower()
        mask = (
            display_df["product_name"].astype(str).str.lower().str.contains(q, na=False)
            | display_df["category"].astype(str).str.lower().str.contains(q, na=False)
            | display_df["region"].astype(str).str.lower().str.contains(q, na=False)
        )
        display_df = display_df[mask]

    exp_meta, exp_dl = st.columns([2, 1], vertical_alignment="center")
    with exp_meta:
        st.caption(f"Showing **{len(display_df):,}** of **{len(filtered_df):,}** filtered records")
    with exp_dl:
        csv_data = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇ Download Filtered CSV",
            data=csv_data,
            file_name="business_data_filtered.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )

    col_config = {
        "revenue": st.column_config.NumberColumn("Revenue", format="%.2f"),
        "profit": st.column_config.NumberColumn("Profit", format="%.2f"),
        "cost": st.column_config.NumberColumn("Cost", format="%.2f"),
        "units_sold": st.column_config.NumberColumn("Units Sold", format="%d"),
        "sale_date": st.column_config.DateColumn("Sale Date", format="YYYY-MM-DD"),
        "product_name": st.column_config.TextColumn("Product"),
        "category": st.column_config.TextColumn("Category"),
        "region": st.column_config.TextColumn("Region"),
    }

    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
        height=480,
        column_config=col_config,
    )
