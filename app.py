import os
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

# Optional Groq integration for the AI chatbot.
try:
    from langchain_groq import ChatGroq
except ImportError:
    ChatGroq = None


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Business Intelligence Platform",
    page_icon="📊",
    layout="wide",
)

st.title("📊 AI-Powered Business Intelligence Platform")
st.caption(
    "Business Data Analytics | Interactive Dashboard | AI Chatbot"
)

# Local backend URL.
# When deploying, set FASTAPI_URL to your deployed backend URL.
API_URL = os.getenv(
    "FASTAPI_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


# --------------------------------------------------
# 2. OPTIONAL GROQ AI CONFIGURATION
# --------------------------------------------------

def get_api_key():
    key = os.getenv("GROQ_API_KEY")

    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY")
        except Exception:
            key = None

    return key


llm = None
api_key = get_api_key()

if api_key and ChatGroq:
    try:
        llm = ChatGroq(
            groq_api_key=api_key,
            model="openai/gpt-oss-120b",
            temperature=0,
        )
    except Exception as exc:
        st.sidebar.warning(f"Groq initialization failed: {exc}")

elif not api_key:
    st.sidebar.info(
        "Groq API key is not configured. "
        "The dashboard will still work without the AI chatbot."
    )


# --------------------------------------------------
# 3. DATA COLUMN ALIASES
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


# --------------------------------------------------
# 4. DATA PREPROCESSING
# --------------------------------------------------

def load_data(uploaded_file):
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

    data = data.rename(
        columns={
            column: ALIASES[column]
            for column in data.columns
            if column in ALIASES
        }
    )

    if "revenue" not in data.columns:
        raise ValueError(
            "Your dataset must contain a revenue, sales, "
            "total_sales or amount column."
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
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce",
            )

    data["revenue"] = data["revenue"].fillna(0)
    data["units_sold"] = data["units_sold"].fillna(0)

    if "sale_date" in data.columns:
        data["sale_date"] = pd.to_datetime(
            data["sale_date"],
            errors="coerce",
        )
    else:
        data["sale_date"] = pd.NaT

    if "profit" not in data.columns and "cost" in data.columns:
        data["profit"] = data["revenue"] - data["cost"]

    if "cost" not in data.columns and "profit" in data.columns:
        data["cost"] = data["revenue"] - data["profit"]

    return data


# --------------------------------------------------
# 5. UPLOAD DATASET
# --------------------------------------------------

st.sidebar.header("📁 Business Data Management")

uploaded_file = st.sidebar.file_uploader(
    "Upload your business dataset",
    type=["csv", "xlsx"],
)

if uploaded_file is not None:

    try:
        file_bytes = uploaded_file.getvalue()

        df = load_data(uploaded_file)

        st.session_state["business_data"] = df

        # A signature prevents sending the same upload
        # to FastAPI on every Streamlit rerun.
        signature = (
            f"{uploaded_file.name}_"
            f"{len(file_bytes)}"
        )

        if st.session_state.get("api_uploaded_signature") != signature:

            with st.spinner("Connecting dataset to FastAPI..."):

                response = requests.post(
                    f"{API_URL}/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            file_bytes,
                            uploaded_file.type
                            or "application/octet-stream",
                        )
                    },
                    timeout=60,
                )

            if response.ok:
                result = response.json()

                st.session_state["api_uploaded_signature"] = signature

                st.sidebar.success(
                    "Dataset successfully sent to FastAPI!"
                )

                st.sidebar.write(
                    f"Backend rows: {result['rows']}"
                )

            else:
                st.sidebar.error(
                    f"FastAPI upload failed: {response.text}"
                )

    except requests.exceptions.ConnectionError:
        st.sidebar.warning(
            "FastAPI is not running. "
            "Your local dashboard can still display the dataset."
        )

    except Exception as exc:
        st.error(f"Dataset processing error: {exc}")
        st.stop()


# Restore data after Streamlit reruns.
if "business_data" in st.session_state:
    df = st.session_state["business_data"]

else:
    st.info(
        "Upload your business CSV or Excel dataset "
        "using the sidebar to start."
    )
    st.stop()


if df.empty:
    st.error("The uploaded dataset has no rows.")
    st.stop()


# --------------------------------------------------
# 6. DATA OVERVIEW
# --------------------------------------------------

st.header("📂 Business Data Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Records", f"{len(df):,}")

with col2:
    st.metric(
        "Total Revenue",
        f"{df['revenue'].sum():,.2f}",
    )

with col3:
    st.metric(
        "Total Units Sold",
        f"{df['units_sold'].sum():,.0f}",
    )

if "profit" in df.columns:
    col4, col5 = st.columns(2)

    with col4:
        st.metric(
            "Total Profit",
            f"{df['profit'].fillna(0).sum():,.2f}",
        )

    with col5:
        st.metric(
            "Average Revenue",
            f"{df['revenue'].mean():,.2f}",
        )


# --------------------------------------------------
# 7. FILTERS
# --------------------------------------------------

st.sidebar.header("🔎 Dashboard Filters")

filtered_df = df.copy()

categories = sorted(
    filtered_df["category"].dropna().astype(str).unique()
)

selected_categories = st.sidebar.multiselect(
    "Select Category",
    categories,
    default=categories,
)

filtered_df = filtered_df[
    filtered_df["category"].astype(str).isin(
        selected_categories
    )
]

regions = sorted(
    filtered_df["region"].dropna().astype(str).unique()
)

selected_regions = st.sidebar.multiselect(
    "Select Region",
    regions,
    default=regions,
)

filtered_df = filtered_df[
    filtered_df["region"].astype(str).isin(
        selected_regions
    )
]


# --------------------------------------------------
# 8. FILTERED BUSINESS SUMMARY
# --------------------------------------------------

st.header("📈 Business Performance")

if filtered_df.empty:
    st.warning("No records match the selected filters.")
    st.stop()

total_revenue = filtered_df["revenue"].sum()
total_units = filtered_df["units_sold"].sum()

metric1, metric2, metric3 = st.columns(3)

metric1.metric(
    "Filtered Revenue",
    f"{total_revenue:,.2f}",
)

metric2.metric(
    "Filtered Units Sold",
    f"{total_units:,.0f}",
)

metric3.metric(
    "Average Transaction Revenue",
    f"{filtered_df['revenue'].mean():,.2f}",
)


# --------------------------------------------------
# 9. REVENUE BY CATEGORY
# --------------------------------------------------

st.subheader("Revenue by Category")

category_revenue = (
    filtered_df.groupby("category", as_index=False)["revenue"]
    .sum()
    .sort_values("revenue", ascending=False)
)

fig_category = px.bar(
    category_revenue,
    x="category",
    y="revenue",
    title="Revenue by Category",
    labels={
        "category": "Category",
        "revenue": "Revenue",
    },
    color="category",
)

st.plotly_chart(
    fig_category,
    use_container_width=True,
)


# --------------------------------------------------
# 10. REVENUE BY REGION
# --------------------------------------------------

st.subheader("Revenue by Region")

region_revenue = (
    filtered_df.groupby("region", as_index=False)["revenue"]
    .sum()
    .sort_values("revenue", ascending=False)
)

fig_region = px.pie(
    region_revenue,
    names="region",
    values="revenue",
    title="Revenue Distribution by Region",
)

st.plotly_chart(
    fig_region,
    use_container_width=True,
)


# --------------------------------------------------
# 11. TOP PRODUCTS
# --------------------------------------------------

st.subheader("Top 10 Products by Revenue")

product_revenue = (
    filtered_df.groupby("product_name", as_index=False)["revenue"]
    .sum()
    .sort_values("revenue", ascending=False)
    .head(10)
)

fig_products = px.bar(
    product_revenue,
    x="revenue",
    y="product_name",
    orientation="h",
    title="Top 10 Products",
)

st.plotly_chart(
    fig_products,
    use_container_width=True,
)


# --------------------------------------------------
# 12. REVENUE TREND
# --------------------------------------------------

st.subheader("Revenue Trend")

dated_df = filtered_df.dropna(subset=["sale_date"]).copy()

if not dated_df.empty:

    trend_df = (
        dated_df.groupby(
            pd.Grouper(key="sale_date", freq="ME")
        )["revenue"]
        .sum()
        .reset_index()
    )

    fig_trend = px.line(
        trend_df,
        x="sale_date",
        y="revenue",
        markers=True,
        title="Monthly Revenue Trend",
    )

    st.plotly_chart(
        fig_trend,
        use_container_width=True,
    )

else:
    st.info(
        "Add a valid date or sale_date column "
        "to display the revenue trend."
    )


# --------------------------------------------------
# 13. DATA TABLE
# --------------------------------------------------

st.header("📋 Business Dataset")

st.dataframe(
    filtered_df,
    use_container_width=True,
)

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Dataset",
    data=csv_data,
    file_name="business_data.csv",
    mime="text/csv",
)


# --------------------------------------------------
# 14. FASTAPI BACKEND STATUS
# --------------------------------------------------

st.header("🔌 Backend Connection")

try:
    health_response = requests.get(
        f"{API_URL}/health",
        timeout=5,
    )

    if health_response.ok:
        st.success("FastAPI backend is connected.")
    else:
        st.warning("FastAPI responded, but reported an issue.")

except requests.exceptions.RequestException:
    st.warning("FastAPI backend is currently unavailable.")


# --------------------------------------------------
# 15. OPTIONAL AI CHATBOT
# --------------------------------------------------

st.header("🤖 AI Business Assistant")

if llm is None:

    st.info(
        "The AI chatbot requires a valid GROQ_API_KEY. "
        "Your dashboard and analytics work without it."
    )

else:

    question = st.text_input(
        "Ask a question about your business data",
        placeholder="Example: Which category has the highest revenue?",
    )

    if st.button("Ask AI") and question:

        summary_text = f"""
        Business dataset summary:

        Number of records: {len(filtered_df)}
        Total revenue: {total_revenue}
        Total units sold: {total_units}

        Revenue by category:
        {category_revenue.to_string(index=False)}

        Revenue by region:
        {region_revenue.to_string(index=False)}

        Top products:
        {product_revenue.to_string(index=False)}
        """

        prompt = f"""
        You are a Business Intelligence Analyst.

        Answer the user's question using only the
        business dataset summary below.

        If the information is not available, say so.
        Do not invent business figures.

        {summary_text}

        User question:
        {question}
        """

        try:
            with st.spinner("Analyzing your business question..."):
                answer = llm.invoke(prompt)

            st.write(answer.content)

        except Exception as exc:
            st.error(f"AI chatbot error: {exc}")