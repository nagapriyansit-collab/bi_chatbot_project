import hashlib
import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Business Intelligence Platform",
    page_icon="📊",
    layout="wide",
)

st.title("📊 AI-Powered Business Intelligence Platform")
st.caption("Business Data Analytics | Interactive Dashboard | AI Chatbot")

API_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = 60


# --------------------------------------------------
# 2. DATA COLUMN ALIASES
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
# 3. DATA PREPROCESSING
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


# --------------------------------------------------
# 4. SESSION STATE
# --------------------------------------------------

if "business_data" not in st.session_state:
    st.session_state["business_data"] = None

if "api_uploaded_signature" not in st.session_state:
    st.session_state["api_uploaded_signature"] = None

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []


# --------------------------------------------------
# 5. SIDEBAR AND DATA UPLOAD
# --------------------------------------------------

st.sidebar.header("📁 Business Data Management")
st.sidebar.caption(f"FastAPI backend: {API_URL}")

uploaded_file = st.sidebar.file_uploader(
    "Upload your business dataset",
    type=["csv", "xlsx"],
)

if uploaded_file is not None:
    try:
        file_bytes = uploaded_file.getvalue()
        file_signature = hashlib.sha256(file_bytes).hexdigest()

        # Process locally for the dashboard.
        if st.session_state["api_uploaded_signature"] != file_signature:
            uploaded_file.seek(0)
            df_new = load_data(uploaded_file)
            st.session_state["business_data"] = df_new
            st.session_state["api_uploaded_signature"] = None
            st.session_state["chat_history"] = []
        else:
            df_new = st.session_state["business_data"]

        # Send the file to FastAPI only once per file content.
        if st.session_state["api_uploaded_signature"] != file_signature:
            with st.spinner("Uploading dataset to FastAPI..."):
                response = requests.post(
                    f"{API_URL}/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            file_bytes,
                            uploaded_file.type or "application/octet-stream",
                        )
                    },
                    timeout=REQUEST_TIMEOUT,
                )

            if response.ok:
                result = response.json()
                st.session_state["api_uploaded_signature"] = file_signature
                st.sidebar.success("Dataset uploaded to FastAPI.")
                st.sidebar.write(f"Backend rows: {result['rows']}")
            else:
                st.sidebar.error(f"FastAPI upload failed: {response.text}")

    except requests.exceptions.ConnectionError:
        st.sidebar.error(
            "Cannot connect to FastAPI. Start the backend in another terminal."
        )
    except requests.exceptions.Timeout:
        st.sidebar.error("FastAPI upload timed out. Please try again.")
    except Exception as exc:
        st.error(f"Dataset processing error: {exc}")
        st.stop()


# --------------------------------------------------
# 6. LOAD CURRENT DATA
# --------------------------------------------------

df = st.session_state["business_data"]

if df is None:
    st.info("Upload a CSV or Excel dataset using the sidebar to begin.")
    st.stop()

if df.empty:
    st.error("The uploaded dataset has no rows.")
    st.stop()


# --------------------------------------------------
# 7. FILTERS
# --------------------------------------------------

st.sidebar.header("🔎 Dashboard Filters")

filtered_df = df.copy()

categories = sorted(filtered_df["category"].dropna().astype(str).unique())
selected_categories = st.sidebar.multiselect(
    "Select Category",
    categories,
    default=categories,
)

filtered_df = filtered_df[
    filtered_df["category"].astype(str).isin(selected_categories)
]

regions = sorted(filtered_df["region"].dropna().astype(str).unique())
selected_regions = st.sidebar.multiselect(
    "Select Region",
    regions,
    default=regions,
)

filtered_df = filtered_df[
    filtered_df["region"].astype(str).isin(selected_regions)
]


# --------------------------------------------------
# 8. BUSINESS DATA OVERVIEW
# --------------------------------------------------

st.header("📂 Business Data Overview")

overview_cols = st.columns(3)
overview_cols[0].metric("Total Records", f"{len(df):,}")
overview_cols[1].metric("Total Revenue", f"{df['revenue'].sum():,.2f}")
overview_cols[2].metric("Total Units Sold", f"{df['units_sold'].sum():,.0f}")

if "profit" in df.columns:
    profit_cols = st.columns(2)
    profit_cols[0].metric(
        "Total Profit",
        f"{df['profit'].fillna(0).sum():,.2f}",
    )
    profit_cols[1].metric(
        "Average Revenue",
        f"{df['revenue'].mean():,.2f}",
    )


# --------------------------------------------------
# 9. FILTERED BUSINESS PERFORMANCE
# --------------------------------------------------

st.header("📈 Business Performance")

if filtered_df.empty:
    st.warning("No records match the selected filters.")
    st.stop()

total_revenue = float(filtered_df["revenue"].sum())
total_units = float(filtered_df["units_sold"].sum())
average_revenue = float(filtered_df["revenue"].mean())

metric1, metric2, metric3 = st.columns(3)
metric1.metric("Filtered Revenue", f"{total_revenue:,.2f}")
metric2.metric("Filtered Units Sold", f"{total_units:,.0f}")
metric3.metric("Average Transaction Revenue", f"{average_revenue:,.2f}")


# --------------------------------------------------
# 10. REVENUE BY CATEGORY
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
    labels={"category": "Category", "revenue": "Revenue"},
    color="category",
)
st.plotly_chart(fig_category, use_container_width=True)


# --------------------------------------------------
# 11. REVENUE BY REGION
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
st.plotly_chart(fig_region, use_container_width=True)


# --------------------------------------------------
# 12. TOP PRODUCTS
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
st.plotly_chart(fig_products, use_container_width=True)


# --------------------------------------------------
# 13. REVENUE TREND
# --------------------------------------------------

st.subheader("Revenue Trend")

dated_df = filtered_df.dropna(subset=["sale_date"]).copy()

if not dated_df.empty:
    trend_df = (
        dated_df.groupby(pd.Grouper(key="sale_date", freq="ME"))["revenue"]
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
    st.plotly_chart(fig_trend, use_container_width=True)
else:
    st.info("Add a valid date or sale_date column to display the revenue trend.")


# --------------------------------------------------
# 14. DATA TABLE AND DOWNLOAD
# --------------------------------------------------

st.header("📋 Business Dataset")
st.dataframe(filtered_df, use_container_width=True)

csv_data = filtered_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Filtered Dataset",
    data=csv_data,
    file_name="business_data.csv",
    mime="text/csv",
)


# --------------------------------------------------
# 15. FASTAPI CONNECTION STATUS
# --------------------------------------------------

st.header("🔌 Backend Connection")

try:
    health_response = requests.get(f"{API_URL}/health", timeout=5)
    if health_response.ok:
        st.success("FastAPI backend is connected.")
    else:
        st.warning("FastAPI responded, but reported an issue.")
except requests.exceptions.RequestException:
    st.error("FastAPI backend is currently unavailable.")


# --------------------------------------------------
# 16. AI CHATBOT THROUGH FASTAPI
# --------------------------------------------------

st.header("🤖 AI Business Assistant")
st.caption("Your question is sent to FastAPI. FastAPI calls Groq securely.")

# Show previous conversation messages.
for message in st.session_state["chat_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about your business data...")

if question:
    st.session_state["chat_history"].append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    # Provide the current filtered dataset summary to the backend.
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

    if "profit" in filtered_df.columns:
        summary_parts.extend([
            "",
            f"Total filtered profit: {filtered_df['profit'].fillna(0).sum():,.2f}",
        ])

    if not dated_df.empty:
        summary_parts.extend([
            "",
            "Monthly revenue trend:",
            trend_df.to_string(index=False),
        ])

    data_summary = "\n".join(summary_parts)

    with st.chat_message("assistant"):
        with st.spinner("FastAPI is sending your question to the AI model..."):
            try:
                response = requests.post(
                    f"{API_URL}/chat",
                    json={
                        "question": question,
                        "data_summary": data_summary,
                    },
                    timeout=90,
                )

                if response.ok:
                    answer = response.json().get("answer", "The AI returned an empty response.")
                else:
                    try:
                        detail = response.json().get("detail", response.text)
                    except ValueError:
                        detail = response.text
                    answer = f"Chatbot request failed: {detail}"

            except requests.exceptions.ConnectionError:
                answer = "Cannot connect to FastAPI. Make sure the backend is running."
            except requests.exceptions.Timeout:
                answer = "The chatbot request timed out. Please try again."
            except requests.exceptions.RequestException as exc:
                answer = f"Could not contact the chatbot service: {exc}"

        st.markdown(answer)

    st.session_state["chat_history"].append(
        {"role": "assistant", "content": answer}
    )

if st.button("Clear Chat History"):
    st.session_state["chat_history"] = []
    st.rerun()
