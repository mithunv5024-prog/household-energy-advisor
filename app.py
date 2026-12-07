"""Household Energy Usage Advisor — Generative AI Mini-Project 28 (AI-28).

Tech Stack: Streamlit · Groq API · Pandas · Altair
Critical AI Rule:
- Bill amounts are ALWAYS calculated by the coded slab tariff in Python (`energy_engine.py`).
- AI never computes money values. For what-if questions, Groq returns JSON parameters and Python recomputes the bill.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from energy_engine import (
    ESTIMATED_KWH_PER_AC_HOUR,
    MONTHLY_FIXED_CHARGE,
    REQUIRED_COLUMNS,
    SLAB_TARIFF_TABLE,
    apply_what_if_parameters,
    call_groq_pattern_and_tips,
    call_groq_what_if_parameters,
    compute_usage_analytics,
    validate_and_load_dataframe,
)

load_dotenv()

SAMPLE_CSV_PATH = Path(__file__).resolve().parent / "data" / "energy_usage.csv"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


def resolve_groq_credentials() -> tuple[str | None, str]:
    """Read GROQ_API_KEY and optional GROQ_MODEL strictly from st.secrets or .env (never hardcoded)."""
    api_key: str | None = None
    model_name: str = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)

    try:
        if "GROQ_API_KEY" in st.secrets:
            secret_val = str(st.secrets["GROQ_API_KEY"]).strip()
            if secret_val and secret_val != "your_groq_api_key_here":
                api_key = secret_val
        if "GROQ_MODEL" in st.secrets:
            secret_model = str(st.secrets["GROQ_MODEL"]).strip()
            if secret_model:
                model_name = secret_model
    except Exception:
        # st.secrets raises when no secrets.toml exists locally; fall back cleanly to .env / env vars
        pass

    if not api_key:
        env_val = os.getenv("GROQ_API_KEY", "").strip()
        if env_val and env_val != "your_groq_api_key_here":
            api_key = env_val

    return api_key, model_name


def render_custom_styles() -> None:
    st.markdown(
        """
        <style>
        .bill-card {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #f8fafc;
            padding: 1.35rem 1.5rem;
            border-radius: 14px;
            border: 1px solid #334155;
            margin-bottom: 1rem;
        }
        .bill-card h3 {
            margin: 0 0 0.35rem 0;
            font-size: 1.05rem;
            color: #93c5fd;
            font-weight: 600;
        }
        .bill-card .big-amount {
            font-size: 2.05rem;
            font-weight: 800;
            color: #38bdf8;
            margin: 0.15rem 0;
        }
        .bill-card .sub-note {
            font-size: 0.86rem;
            color: #cbd5e1;
            margin-top: 0.3rem;
        }
        .savings-card {
            background: linear-gradient(135deg, #064e3b 0%, #065f46 100%);
            color: #ecfdf5;
            padding: 1.35rem 1.5rem;
            border-radius: 14px;
            border: 1px solid #10b981;
            margin-bottom: 1rem;
        }
        .savings-card h3 {
            margin: 0 0 0.35rem 0;
            font-size: 1.05rem;
            color: #a7f3d0;
            font-weight: 600;
        }
        .savings-card .big-amount {
            font-size: 2.05rem;
            font-weight: 800;
            color: #34d399;
            margin: 0.15rem 0;
        }
        .tip-box {
            background-color: rgba(30, 41, 59, 0.05);
            border-left: 4px solid #0284c7;
            padding: 0.85rem 1.1rem;
            border-radius: 6px;
            margin-bottom: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_usage_trend_chart(daily_df: pd.DataFrame, peak_threshold: float) -> alt.Chart:
    """Build interactive daily usage trend chart with peak days highlighted in red/amber."""
    plot_df = daily_df.copy()
    plot_df["Status"] = plot_df["is_peak"].map({True: "Peak Day (Top 10%)", False: "Normal Day"})
    plot_df.loc[plot_df["kwh_used"] == 0, "Status"] = "Zero-Usage Day (0 kWh)"

    base_line = (
        alt.Chart(plot_df)
        .mark_line(color="#2563eb", strokeWidth=2.2)
        .encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y("kwh_used:Q", title="Daily Electricity Usage (kWh)"),
            tooltip=[
                alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                alt.Tooltip("day_name:N", title="Day"),
                alt.Tooltip("kwh_used:Q", title="Usage (kWh)", format=".2f"),
                alt.Tooltip("ac_hours:Q", title="AC Runtime (hrs)", format=".1f"),
                alt.Tooltip("avg_temp_c:Q", title="Avg Outdoor Temp (°C)", format=".1f"),
                alt.Tooltip("occupants:Q", title="Occupants"),
                alt.Tooltip("Status:N", title="Category"),
            ],
        )
    )

    points = (
        alt.Chart(plot_df)
        .mark_circle()
        .encode(
            x="date:T",
            y="kwh_used:Q",
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=["Normal Day", "Peak Day (Top 10%)", "Zero-Usage Day (0 kWh)"],
                    range=["#3b82f6", "#dc2626", "#f59e0b"],
                ),
                legend=alt.Legend(orient="top", title="Day Type"),
            ),
            size=alt.condition(
                alt.datum.is_peak,
                alt.value(135),
                alt.value(45),
            ),
            tooltip=[
                alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                alt.Tooltip("day_name:N", title="Day"),
                alt.Tooltip("kwh_used:Q", title="Usage (kWh)", format=".2f"),
                alt.Tooltip("ac_hours:Q", title="AC Runtime (hrs)", format=".1f"),
                alt.Tooltip("avg_temp_c:Q", title="Avg Outdoor Temp (°C)", format=".1f"),
                alt.Tooltip("occupants:Q", title="Occupants"),
                alt.Tooltip("Status:N", title="Category"),
            ],
        )
    )

    threshold_rule = (
        alt.Chart(pd.DataFrame({"threshold": [peak_threshold]}))
        .mark_rule(color="#dc2626", strokeDash=[6, 4], strokeWidth=1.5)
        .encode(y="threshold:Q")
    )

    return (base_line + points + threshold_rule).properties(height=370).interactive()


def main() -> None:
    st.set_page_config(
        page_title="Household Energy Usage Advisor | AI-28",
        page_icon="⚡",
        layout="wide",
    )
    render_custom_styles()

    api_key, model_name = resolve_groq_credentials()

    st.title("⚡ Household Energy Usage Advisor")
    st.caption(
        "Generative AI Mini-Project 28 (AI-28) · Analyses daily electricity meter readings with **Pandas**, "
        "calculates bills strictly via a **coded progressive slab tariff**, and uses **Groq AI** for pattern explanations, "
        "personalized saving tips, and JSON-driven what-if simulations."
    )

    # Responsible AI Banner
    st.info(
        "**Responsible AI & Tariff Notice:** The slab tariff table used in this advisor is an **illustrative sample "
        "domestic rate** (not an official DISCOM/utility tariff). All bill totals, kWh counts, and monetary savings are "
        "computed 100% deterministically in Python — never by the LLM. **Please do not upload real personal, billing, "
        "or confidential household data.**"
    )

    # Sidebar: Data Source, Slab Tariff Reference & API Status
    with st.sidebar:
        st.header("📂 Data Input")
        uploaded_file = st.file_uploader(
            "Upload daily meter CSV (`energy_usage.csv`)",
            type=["csv"],
            help=f"Required columns: {', '.join(REQUIRED_COLUMNS)}",
        )
        use_sample = st.checkbox(
            "Load built-in sample dataset (`data/energy_usage.csv`, 122 days)",
            value=(uploaded_file is None),
            disabled=(uploaded_file is not None),
        )

        if SAMPLE_CSV_PATH.exists():
            st.download_button(
                label="⬇️ Download Sample energy_usage.csv",
                data=SAMPLE_CSV_PATH.read_bytes(),
                file_name="energy_usage.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.divider()
        st.subheader("🔑 Groq API Status")
        if api_key:
            st.success(f"API Key loaded (`st.secrets` / `.env`)\n\nModel: `{model_name}`")
        else:
            st.warning(
                "`GROQ_API_KEY` not detected in `st.secrets` or `.env`. "
                "Pandas analytics, charts, slab billing, and manual what-if billing work offline; "
                "add `GROQ_API_KEY` to enable live AI insights and natural-language what-if extraction."
            )

        st.divider()
        st.subheader("📋 Sample Monthly Slab Tariff")
        tariff_display_df = pd.DataFrame(
            [
                {
                    "Monthly Slab": t["slab"],
                    "Sample Rate (Rs./kWh)": f"Rs. {float(t['rate']):.2f}",  # type: ignore[arg-type]
                }
                for t in SLAB_TARIFF_TABLE
            ]
        )
        st.table(tariff_display_df)
        st.caption(
            f"+ Rs. {MONTHLY_FIXED_CHARGE:.2f}/month fixed meter charge. "
            f"AC simulation uses {ESTIMATED_KWH_PER_AC_HOUR} kWh/AC-hour. Sample rate only."
        )

    # Step 1: Load & Validate CSV
    raw_df: pd.DataFrame | None = None
    source_label = ""

    if uploaded_file is not None:
        source_label = f"Uploaded file: `{uploaded_file.name}`"
        try:
            if uploaded_file.size == 0:
                st.error("The uploaded CSV file is completely empty (0 bytes). Please upload a valid CSV file.")
                st.stop()
            raw_df = pd.read_csv(uploaded_file)
        except pd.errors.EmptyDataError:
            st.error("The uploaded CSV file contains no parseable columns or rows. Please upload a valid CSV.")
            st.stop()
        except Exception as exc:
            st.error(f"Could not read the uploaded file as a valid CSV: {exc}")
            st.stop()
    elif use_sample:
        if not SAMPLE_CSV_PATH.exists():
            st.error("Sample file `data/energy_usage.csv` was not found in the repository.")
            st.stop()
        source_label = "Built-in sample dataset (`data/energy_usage.csv`)"
        raw_df = pd.read_csv(SAMPLE_CSV_PATH)
    else:
        st.warning("Please upload a CSV file using the sidebar uploader or tick **Load built-in sample dataset**.")
        st.stop()

    validation = validate_and_load_dataframe(raw_df)
    if not validation.is_valid or validation.df is None:
        st.error("### ❌ CSV Validation Failed")
        for err in validation.errors:
            st.markdown(f"- {err}")
        st.info(f"Required CSV columns: `{', '.join(REQUIRED_COLUMNS)}`")
        st.stop()

    df = validation.df
    for warn in validation.warnings:
        st.warning(warn)

    # Optional multi-household filter if CSV has >1 house_id
    house_ids = sorted(df["house_id"].unique().tolist())
    if len(house_ids) > 1:
        selected_house = st.selectbox("Select Household ID (`house_id`):", options=["All Households"] + house_ids)
        if selected_house != "All Households":
            df = df[df["house_id"] == selected_house].reset_index(drop=True)

    analytics = compute_usage_analytics(df)
    metrics = analytics["metrics"]
    bill_summary = analytics["bill_summary"]

    # Data Preview Section (st.dataframe requirement)
    with st.expander(f"📄 Data Preview — {source_label} ({len(df)} rows)", expanded=True):
        preview_df = df[REQUIRED_COLUMNS].copy()
        preview_df["date"] = preview_df["date"].dt.strftime("%Y-%m-%d")
        st.dataframe(preview_df, use_container_width=True, height=230)

    # Top KPI Metrics Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Consumption", f"{metrics['total_kwh']:,.2f} kWh", f"{metrics['total_days']} days")
    k2.metric("Daily Avg Usage", f"{metrics['avg_daily_kwh']:.2f} kWh/day")
    k3.metric("Total AC Runtime", f"{metrics['total_ac_hours']:,.1f} hrs", f"{metrics['avg_daily_ac_hours']:.1f} hrs/day")
    k4.metric("Peak Usage Days", f"{metrics['peak_days_count']} days", f"≥ {analytics['peak_threshold_kwh']:.2f} kWh")
    k5.metric("Avg Outdoor Temp", f"{metrics['avg_temp_c']:.1f} °C", f"{metrics['hot_days_count']} days ≥ 33°C")

    st.divider()

    # Bill Estimate Card & Usage Trend Chart
    left_col, right_col = st.columns([1.05, 1.55])

    with left_col:
        st.subheader("💳 Coded Slab Bill Estimate")
        st.markdown(
            f"""
            <div class="bill-card">
                <h3>ESTIMATED TOTAL ELECTRICITY BILL ({bill_summary['num_months']} MONTHS)</h3>
                <div class="big-amount">Rs. {bill_summary['total_bill']:,.2f}</div>
                <div class="sub-note">
                    Average Monthly Bill: <b>Rs. {bill_summary['avg_monthly_bill']:,.2f}/month</b><br/>
                    Energy Slab Charges: Rs. {bill_summary['total_energy_charge']:,.2f} &nbsp;|&nbsp;
                    Fixed Charges: Rs. {bill_summary['total_fixed_charge']:,.2f}<br/>
                    <i>Calculated 100% by coded Python slab tariff (sample rate, non-official)</i>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("**Slab-Wise Energy Charge Breakdown (All Months Combined)**")
        st.dataframe(bill_summary["combined_slab_df"], use_container_width=True, hide_index=True)

    with right_col:
        st.subheader("📈 Daily Usage Trend (Peak Days Highlighted)")
        trend_chart = build_usage_trend_chart(analytics["daily_df"], analytics["peak_threshold_kwh"])
        st.altair_chart(trend_chart, use_container_width=True)

    # Tabs for Daily / Weekly / Monthly / Peak & Zero-Usage Pandas Aggregations
    st.subheader("📊 Pandas Usage Aggregations (Daily · Weekly · Monthly · Peak Days)")
    tab_monthly, tab_weekly, tab_peak, tab_daily = st.tabs(
        ["📅 Monthly Usage & Slab Bills", "📆 Weekly Usage", "🔥 Peak & Zero-Usage Days", "📋 Daily Breakdown"]
    )

    with tab_monthly:
        monthly_display = analytics["monthly_df"].rename(
            columns={
                "month": "Billing Month",
                "days_recorded": "Days",
                "total_kwh": "Total kWh",
                "avg_daily_kwh": "Avg Daily kWh",
                "total_ac_hours": "Total AC Hours",
                "avg_temp_c": "Avg Temp (°C)",
                "highest_slab": "Highest Slab Crossed",
                "energy_charge": "Energy Charge (Rs.)",
                "fixed_charge": "Fixed Charge (Rs.)",
                "total_bill": "Estimated Bill (Rs.)",
            }
        )
        st.dataframe(monthly_display, use_container_width=True, hide_index=True)

    with tab_weekly:
        weekly_display = analytics["weekly_df"].rename(
            columns={
                "week_start": "Week Starting",
                "days": "Days",
                "total_kwh": "Weekly kWh",
                "avg_daily_kwh": "Avg Daily kWh",
                "total_ac_hours": "AC Hours",
                "avg_temp_c": "Avg Temp (°C)",
            }
        )
        st.dataframe(weekly_display, use_container_width=True, hide_index=True)

    with tab_peak:
        p_col1, p_col2 = st.columns([1.4, 1])
        with p_col1:
            st.markdown(f"**Top Peak Consumption Days (≥ {analytics['peak_threshold_kwh']:.2f} kWh)**")
            peak_disp = analytics["peak_days_df"][
                ["date", "day_name", "kwh_used", "ac_hours", "avg_temp_c", "occupants"]
            ].copy()
            if not peak_disp.empty:
                peak_disp["date"] = peak_disp["date"].dt.strftime("%Y-%m-%d")
            st.dataframe(peak_disp, use_container_width=True, hide_index=True)
        with p_col2:
            st.markdown("**Zero-Usage Days (`kwh_used == 0`)**")
            if analytics["zero_days_df"].empty:
                st.info("No zero-usage days recorded in this dataset.")
            else:
                z_disp = analytics["zero_days_df"][["date", "day_name", "kwh_used", "ac_hours", "occupants"]].copy()
                z_disp["date"] = z_disp["date"].dt.strftime("%Y-%m-%d")
                st.dataframe(z_disp, use_container_width=True, hide_index=True)

    with tab_daily:
        daily_disp = analytics["daily_df"][
            ["date", "day_name", "house_id", "kwh_used", "ac_hours", "occupants", "avg_temp_c", "is_peak"]
        ].copy()
        daily_disp["date"] = daily_disp["date"].dt.strftime("%Y-%m-%d")
        st.dataframe(daily_disp, use_container_width=True, hide_index=True, height=280)

    st.divider()

    # Section 1 of AI Features: Pattern Explanation & 5 Specific Saving Tips
    st.subheader("🤖 AI Usage Pattern Summary & 5 Specific Saving Tips (Groq API)")
    st.caption(
        "Only compact Pandas summary metrics and the top 7 peak days are sent to Groq — never the full CSV and never any monetary columns."
    )

    dataset_signature = f"{source_label}_{len(df)}_{metrics['total_kwh']}"
    if st.session_state.get("dataset_signature") != dataset_signature:
        st.session_state["dataset_signature"] = dataset_signature
        st.session_state.pop("ai_insights", None)
        st.session_state.pop("what_if_result", None)
        st.session_state.pop("what_if_json", None)

    generate_insights_clicked = st.button(
        "✨ Generate AI Usage Summary & 5 Saving Tips",
        type="primary",
        disabled=(api_key is None),
    )

    if generate_insights_clicked:
        if not api_key:
            st.error("Missing `GROQ_API_KEY`. Please configure it in `.env` or Streamlit `st.secrets`.")
        else:
            with st.spinner(f"Analysing compact Pandas summary with Groq (`{model_name}`)..."):
                try:
                    st.session_state["ai_insights"] = call_groq_pattern_and_tips(
                        api_key=api_key,
                        model_name=model_name,
                        analytics=analytics,
                    )
                except ValueError as val_err:
                    st.error(f"Invalid AI Output Format: {val_err}")
                except Exception as api_err:
                    st.error(
                        f"Groq API Error while generating insights: {api_err}. "
                        "Please verify your `GROQ_API_KEY`, network connection, or rate limit."
                    )

    if "ai_insights" in st.session_state:
        insights: dict[str, Any] = st.session_state["ai_insights"]
        st.markdown("#### 🔍 Plain-Language Usage Pattern Analysis")
        st.write(insights["pattern_explanation"])

        st.markdown("#### 💡 5 Specific Actionable Saving Tips (Linked to Your Data Patterns)")
        for idx, tip in enumerate(insights["saving_tips"], start=1):
            st.markdown(
                f"""
                <div class="tip-box">
                    <b>{idx}. {tip['title']}</b><br/>
                    <small><b>Observed Pattern:</b> {tip['linked_pattern']}</small><br/>
                    <span><b>Recommended Action:</b> {tip['action']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()

    # Section 2 of AI Features: JSON-Driven What-If Bill Comparison
    st.subheader("🧮 What-If Savings Simulator (AI JSON Parameters → Python Slab Re-Calculation)")
    st.caption(
        "**Critical AI Rule Enforcement:** Groq translates your question into JSON simulation parameters only. "
        "Python applies those parameters in Pandas and recomputes the before/after bill using the coded slab tariff."
    )

    preset_questions = [
        "Custom question (type below)",
        "What if we cut AC usage by 2 hours per day on hot days above 33°C?",
        "What if we reduce AC hours by 25% across all days and save 1 kWh daily from switching to LED bulbs?",
        "What if we cut weekend AC usage by 3 hours per day?",
        "What if we reduce overall electricity usage by 15% during 2026-06?",
    ]
    chosen_preset = st.selectbox("Try an example what-if question or write your own:", options=preset_questions)
    default_q = "" if chosen_preset == preset_questions[0] else chosen_preset

    user_what_if = st.text_input(
        "Ask a What-If Scenario Question:",
        value=default_q,
        placeholder="e.g., What if we cut AC usage by 2 hours on days hotter than 33°C?",
    )

    sim_col1, sim_col2 = st.columns([1, 1])
    with sim_col1:
        run_ai_what_if = st.button(
            "🤖 Run AI JSON What-If Simulation (Groq + Python Slab Calculator)",
            type="primary",
            disabled=(api_key is None),
            use_container_width=True,
        )

    with sim_col2:
        with st.expander("⚙️ Optional: Test Manual JSON Parameters Offline (No API needed)"):
            manual_ac_cut = st.slider("Reduce AC hours/day", 0.0, 6.0, 2.0, 0.5)
            manual_hot_only = st.checkbox("Apply only on hot days (≥ 33°C)", value=True)
            if st.button("Run Manual Parameter Simulation in Python", use_container_width=True):
                manual_params = {
                    "is_valid": True,
                    "scenario_name": f"Manual: Cut AC by {manual_ac_cut} hrs/day"
                    + (" on ≥33°C days" if manual_hot_only else ""),
                    "ac_hours_reduction_per_day": manual_ac_cut,
                    "ac_hours_percent_reduction": 0.0,
                    "overall_kwh_percent_reduction": 0.0,
                    "flat_daily_kwh_reduction": 0.0,
                    "apply_only_hot_days_above_c": 33.0 if manual_hot_only else None,
                    "apply_only_weekends": False,
                    "apply_only_peak_ac_days_above_hours": None,
                    "target_month": None,
                    "assumption_note": "Direct manual parameter test executed through the same Python slab calculator.",
                }
                st.session_state["what_if_json"] = manual_params
                st.session_state["what_if_result"] = apply_what_if_parameters(df, manual_params)

    if run_ai_what_if:
        if not user_what_if.strip():
            st.warning("Please enter a what-if question before running the simulation.")
        elif not api_key:
            st.error("Missing `GROQ_API_KEY`. Configure it in `.env` or `st.secrets`.")
        else:
            with st.spinner("Extracting JSON parameters via Groq and recomputing slab bill in Python..."):
                try:
                    extracted_json = call_groq_what_if_parameters(
                        api_key=api_key,
                        model_name=model_name,
                        analytics=analytics,
                        user_question=user_what_if,
                    )
                    st.session_state["what_if_json"] = extracted_json
                    if not extracted_json.get("is_valid", True):
                        st.session_state.pop("what_if_result", None)
                        st.warning(
                            f"Could not simulate that request: {extracted_json.get('assumption_note', 'Unrelated or invalid scenario.')}"
                        )
                    else:
                        st.session_state["what_if_result"] = apply_what_if_parameters(df, extracted_json)
                except ValueError as val_err:
                    st.error(f"Invalid What-If Input or AI JSON Output: {val_err}")
                except Exception as api_err:
                    st.error(
                        f"Groq API Error during what-if parameter extraction: {api_err}. "
                        "Please check your API key, model availability, or network connection."
                    )

    if "what_if_result" in st.session_state:
        res = st.session_state["what_if_result"]
        c_base, c_new, c_save = st.columns(3)

        with c_base:
            st.markdown(
                f"""
                <div class="bill-card">
                    <h3>CURRENT BASELINE BILL</h3>
                    <div class="big-amount">Rs. {res['baseline_total_bill']:,.2f}</div>
                    <div class="sub-note">Total Usage: <b>{res['baseline_total_kwh']:,.2f} kWh</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_new:
            st.markdown(
                f"""
                <div class="bill-card">
                    <h3>WHAT-IF RECOMPUTED BILL</h3>
                    <div class="big-amount">Rs. {res['simulated_total_bill']:,.2f}</div>
                    <div class="sub-note">Simulated Usage: <b>{res['simulated_total_kwh']:,.2f} kWh</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_save:
            st.markdown(
                f"""
                <div class="savings-card">
                    <h3>PYTHON SLAB SAVINGS ({res['pct_bill_saved']:.1f}%)</h3>
                    <div class="big-amount">Rs. {res['bill_saved']:,.2f}</div>
                    <div class="sub-note">
                        Energy Saved: <b>{res['kwh_saved']:,.2f} kWh</b> across {res['days_affected']} days<br/>
                        Avg Savings: <b>Rs. {res['avg_monthly_savings']:,.2f}/month</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if res["assumption_note"]:
            st.caption(f"**Scenario:** {res['scenario_name']} — {res['assumption_note']}")

        comp_col1, comp_col2 = st.columns([1.45, 1])
        with comp_col1:
            st.markdown("**Month-by-Month Slab Bill Comparison (Computed in Pandas)**")
            comp_disp = res["monthly_comparison_df"].rename(
                columns={
                    "month": "Month",
                    "total_kwh_baseline": "Baseline kWh",
                    "highest_slab_baseline": "Baseline Slab",
                    "total_bill_baseline": "Baseline Bill (Rs.)",
                    "total_kwh_what_if": "What-If kWh",
                    "highest_slab_what_if": "What-If Slab",
                    "total_bill_what_if": "What-If Bill (Rs.)",
                    "kwh_saved": "kWh Saved",
                    "bill_saved_rs": "Bill Saved (Rs.)",
                }
            )
            st.dataframe(comp_disp, use_container_width=True, hide_index=True)

        with comp_col2:
            st.markdown("**JSON Parameters Returned by AI (No Money Values)**")
            st.code(json.dumps(st.session_state.get("what_if_json", {}), indent=2), language="json")


if __name__ == "__main__":
    main()
