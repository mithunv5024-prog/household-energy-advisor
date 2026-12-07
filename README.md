# ⚡ Household Energy Usage Advisor (`AI-28`)

**Generative AI Mini-Project 28** — An interactive **Streamlit + Pandas + Groq API** web application that analyses daily household electricity meter readings, computes progressive slab electricity bills 100% deterministically in Python, explains consumption patterns in plain language, provides 5 data-linked saving tips, and runs JSON-driven "What-If" bill savings simulations.

---

## 🌐 Live App Link

- **Streamlit Community Cloud:** *(Deploy directly from this GitHub repo `mithunv5024-prog/household-energy-advisor` -> Entry point: `app.py` -> Add `GROQ_API_KEY` in Streamlit App Secrets; update your live URL here once deployed: `https://mithunv5024-prog-household-energy-advisor.streamlit.app`)*

---

## 1. Problem Statement & Dataset Source

### Problem
Households receive monthly electricity bills as a single lump-sum figure without visibility into **which days, outdoor temperature spikes, occupancy shifts, or AC runtime habits** pushed them into higher progressive tariff slabs—or how much a specific habit change would actually save under slab billing.

### Dataset Source (`data/energy_usage.csv`)
- **Source:** Synthetic daily household meter dataset generated deterministically via `scripts/generate_sample_data.py` (`seed=42`) so **no real personal or confidential household data** is used.
- **Size:** **122 daily rows** (April 1, 2026 – July 31, 2026; exceeds the 90-row minimum requirement).
- **Schema:**
  - `date` — Daily meter date (`YYYY-MM-DD`)
  - `house_id` — Household identifier (`H-101`)
  - `kwh_used` — Daily electricity units consumed (`kWh`)
  - `ac_hours` — Daily hours of air-conditioner runtime
  - `occupants` — Number of people at home
  - `avg_temp_c` — Average outdoor temperature (`°C`)
- **Built-in Edge Cases:**
  - Includes **2 zero-usage vacation days** (`2026-05-16` and `2026-05-17`, `0.0 kWh`, `0.0 ac_hours`, `0 occupants`).
  - Spans months in different progressive tariff tiers (`201 - 400 kWh` in April & July; `Above 400 kWh` in May & June) and demonstrates **downward slab crossing** during what-if simulations.

---

## 2. Coded Sample Slab Tariff (Critical AI Rule Compliance)

> **CRITICAL AI RULE:** Bill amounts and monetary savings are **100% calculated in Python (`energy_engine.py`)** using the coded slab tariff below. The LLM **never** receives bill columns and **never** computes money values.

| Monthly Consumption Slab | Sample Rate (Rs. / kWh) |
| :--- | :---: |
| `0 - 100 kWh` | Rs. 3.50 |
| `101 - 200 kWh` | Rs. 5.00 |
| `201 - 400 kWh` | Rs. 6.50 |
| `Above 400 kWh` | Rs. 8.00 |

*(Plus a sample fixed meter charge of `Rs. 50.00 / month`. Note: This is an illustrative sample domestic tariff for educational simulation, **not** an official utility/DISCOM rate.)*

---

## 3. AI Workflow, Model & Prompts

### Model Used
- **Groq API Model:** `llama-3.3-70b-versatile` (configurable via `GROQ_MODEL` in `.env` or `st.secrets`).
- **API Key Handling:** Loaded strictly from `st.secrets["GROQ_API_KEY"]` or `.env` (`os.getenv("GROQ_API_KEY")`). Zero hardcoded or committed keys.

### End-to-End Architecture & Prompt Workflow
1. **Pandas Ingestion & Validation (`energy_engine.py`):** Validates required columns, empty files, date parsing, and value bounds; computes daily, weekly, monthly usage, peak days (`>= 90th percentile`), correlations, and monthly progressive slab bills.
2. **Compact Slice Extraction (`build_compact_prompt_payloads`):** Instead of pasting the entire 122-row CSV into prompts, Python extracts a ~1.5 KB summary of pre-computed Pandas metrics, monthly non-monetary kWh totals, and only the **top 7 peak days**.
3. **Prompt 1 — Pattern Explanation & 5 Specific Tips (`prompts/pattern_and_tips_prompt.txt`):**
   - Requests strict JSON (`pattern_explanation` + `saving_tips` array of length 5).
   - Each tip requires `title`, `linked_pattern` (referencing actual Pandas numbers), and `action`, with a strict ban on currency values.
4. **Prompt 2 — What-If JSON Parameter Extractor (`prompts/what_if_json_prompt.txt`):**
   - Converts natural-language user questions (e.g., *"What if we cut AC usage by 2 hours per day on hot days above 33°C?"*) into structured JSON simulation parameters (`ac_hours_reduction_per_day`, `apply_only_hot_days_above_c`, `apply_only_weekends`, `target_month`, etc.).
   - Python (`apply_what_if_parameters`) applies those parameters to the DataFrame in Pandas and re-runs `compute_dataset_bill_summary()` to compute the exact slab savings (`Rs. 1,280.40` / `15.09%` on the sample scenario).

*(All prompt templates, including the initial v1 prompt used before iteration, are saved in the [`prompts/`](prompts/) folder.)*

---

## 4. Test Results Summary (Pass / Fail)

**12 automated test inputs** were executed via `pytest tests/test_advisor.py -v` — **12 / 12 PASSED** (full details in [`test-log.md`](test-log.md)):

| Test ID | Description | Result |
| :--- | :--- | :---: |
| `TC-01` | Valid 122-row sample CSV end-to-end analytics & 4-month slab bill (`Rs. 8,482.55`) | **PASS** |
| `TC-02` | Empty CSV upload rejected with clear UI message | **PASS** |
| `TC-03` | Wrong CSV missing `ac_hours` & `avg_temp_c` rejected naming missing columns | **PASS** |
| `TC-04` | Negative `kwh_used` and `ac_hours > 24` rejected cleanly | **PASS** |
| `TC-05` | **Edge Case:** Day with zero usage (`0.0 kWh`) handled safely with warning & zero energy charge | **PASS** |
| `TC-06` | **Edge Case:** Single month (`450 kWh`) crossing all 4 tariff slabs (`Rs. 2,600.00`) | **PASS** |
| `TC-07` | Exact tariff boundary crossing (`200 kWh` -> `201 kWh` adds `Rs. 6.50`) | **PASS** |
| `TC-08` | What-If JSON hot-day AC cut (`>= 33°C`) crosses May down from `Above 400` to `201-400 kWh` slab | **PASS** |
| `TC-09` | Scoped What-If (`weekends` + `target_month="2026-06"`) leaves other months unchanged | **PASS** |
| `TC-10` | Prompt payload compactness check (< 2.5 KB, top 7 peak rows only, zero money columns) | **PASS** |
| `TC-11` | Malformed / markdown-fenced AI output error handling | **PASS** |
| `TC-12` | Currency guardrail scrubber & strict 5-tip schema enforcement | **PASS** |

---

## 5. Prompt Improvement & Honest Re-Test Report

- **Change Made:** Upgraded from `prompts/v1_initial_prompt.txt` (unstructured prose prompt) to `prompts/pattern_and_tips_prompt.txt` enforcing JSON output with a mandatory `"linked_pattern"` field on each of the 5 tips and explicit currency prohibitions.
- **Did it help?** **Yes, substantially** for data grounding and rule compliance: tip-count errors dropped to zero (always 5 tips), every tip cited an exact household metric (such as `7.9 hrs` AC on `>= 33°C` days vs `1.7 hrs` on cooler days), and hallucinated rupee savings disappeared. The minor trade-off is slightly less conversational prose and ~120 extra JSON structure tokens per response. Full notes are documented in [`test-log.md`](test-log.md).

---

## 6. Responsible AI Checks

1. **Sample Tariff Disclaimer:** Clearly disclosed in both the Streamlit UI banner, sidebar tariff card, and documentation that the progressive slab table is an **illustrative sample rate**, not an official government/DISCOM tariff.
2. **Deterministic Billing & Hallucination Prevention:** All counts, averages, filters, correlations, and rupee amounts are computed exclusively in Pandas/Python; regex guardrails (`sanitize_currency_from_text`) ensure the LLM never outputs monetary claims.
3. **Pattern-Linked Tips Verification:** Tips are validated for schema completeness and linked directly to observed Pandas patterns in the uploaded dataset.
4. **Privacy & Data Minimization:** Uses synthetic household data (`H-101`), warns users in the UI **not to upload real personal or confidential utility data**, and transmits only compact aggregated statistics (never raw full CSVs) to the Groq API.

---

## 7. Local Setup & Streamlit Cloud Deployment

```bash
# 1. Clone repository
git clone https://github.com/mithunv5024-prog/household-energy-advisor.git
cd household-energy-advisor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure Groq API key (never commit .env!)
cp .env.example .env
# Edit .env and set GROQ_API_KEY=gsk_...

# 4. Run tests & launch Streamlit app
pytest tests/test_advisor.py -v
streamlit run app.py
```

### Deploying on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub (`mithunv5024-prog`).
2. Click **Create app** -> Select repository `mithunv5024-prog/household-energy-advisor`, branch `main`, main file `app.py`.
3. Open **Advanced settings -> Secrets** and paste:
   ```toml
   GROQ_API_KEY = "gsk_your_actual_groq_api_key"
   GROQ_MODEL = "llama-3.3-70b-versatile"
   ```
4. Click **Deploy!** The app runs end-to-end immediately on the built-in 122-row `data/energy_usage.csv` or any uploaded CSV.
