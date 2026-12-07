# Test Log — Household Energy Usage Advisor (AI-28)

## 1. Automated & End-to-End Test Results (12 Test Inputs)

All 12 test cases are automated in `tests/test_advisor.py` and verified against the Pandas analytics engine, coded slab tariff calculator, and AI JSON validation layer (`pytest tests/test_advisor.py -v`).

| Test ID | Test Input / Scenario | Expected Outcome | Actual Result | Status |
| :--- | :--- | :--- | :--- | :---: |
| **TC-01** | **End-to-End Valid Sample CSV** (`data/energy_usage.csv`, 122 daily rows, Apr–Jul 2026) | Loads cleanly, computes daily/weekly/monthly usage, highlights 12 peak days, calculates 4-month total bill (`Rs. 8,482.55` for `1,507.56 kWh`). | Validated 122 rows, 4 months, `1,507.56 kWh`, bill `Rs. 8,482.55`. | **PASS** |
| **TC-02** | **Empty CSV File** (0 rows / empty DataFrame) | Rejects upload and displays clear error: `"The uploaded CSV file is empty (0 rows)..."` without crashing UI. | Returned `is_valid=False` with explicit empty-file error message. | **PASS** |
| **TC-03** | **Missing Required Columns** (CSV missing `ac_hours` and `avg_temp_c`) | Rejects upload and explicitly names missing columns (`ac_hours, avg_temp_c`). | Returned `is_valid=False` listing `ac_hours, avg_temp_c`. | **PASS** |
| **TC-04** | **Out-of-Range / Negative Values** (`kwh_used = -4.0`, `ac_hours = 27.0`) | Rejects negative electricity usage and AC runtime > 24 hours/day. | Caught both domain errors cleanly before calculation. | **PASS** |
| **TC-05** | **Mandatory Edge Case — Day with Zero Usage** (`kwh_used = 0.0`, `ac_hours = 0.0`, `occupants = 0` on 2026-05-16 & 2026-05-17) | Accepts 0.0 kWh days safely, displays non-blocking notice, excludes zero-usage days from peak-day threshold & reductions, bills 0 energy units for that day. | Detected zero-usage day(s), surfaced warning notice, billed accurately (`Rs. 137.50` on 3-day 25 kWh fixture). | **PASS** |
| **TC-06** | **Mandatory Edge Case — Month Crossing All 4 Tariff Slabs** (`450.0 kWh` in one month) | Progressive billing: `100×3.50 + 100×5.00 + 200×6.50 + 50×8.00 = Rs. 2,550.00` + `Rs. 50.00` fixed = `Rs. 2,600.00`. | Computed `energy_charge = Rs. 2,550.00`, `total_bill = Rs. 2,600.00`, slab `Above 400 kWh`. | **PASS** |
| **TC-07** | **Exact Tariff Slab Boundary Crossing** (`200.0 kWh` vs `201.0 kWh`) | `200 kWh` stays in `101 - 200 kWh` (`Rs. 900.00`); `201 kWh` crosses into `201 - 400 kWh` adding exactly `Rs. 6.50` (`Rs. 906.50`). | `200 kWh -> Rs. 900.00`; `201 kWh -> Rs. 906.50` (delta `Rs. 6.50`). | **PASS** |
| **TC-08** | **What-If JSON Slab Down-Crossing** (*"Cut AC by 2 hours/day on hot days >= 33°C"*) | AI JSON parameters applied in Pandas across 60 matching hot days; May drops from `470.60 kWh` (`Above 400 kWh`) down to `392.30 kWh` (`201 - 400 kWh`), saving `162.00 kWh` and `Rs. 1,280.40` (`15.09%`). | Saved `162.00 kWh` and `Rs. 1,280.40`; May crossed down a tariff slab in Python. | **PASS** |
| **TC-09** | **What-If Scoped Filter** (*"Cut weekend AC usage by 3 hours/day during 2026-06"*) | Modifies only weekend rows in `2026-06`; April, May, and July bills remain untouched (`Rs. 0.00` change). | Non-June months had `0.00` delta; June bill reduced deterministically. | **PASS** |
| **TC-10** | **Compact Prompt Payload & No-Money Leak Check** | Prompt payload sends only pre-computed Pandas stats + top 7 peak rows (< 2,500 chars, never full 122-row CSV) and omits all money columns (`total_bill`, `energy_charge`). | Payload length 1,598 chars; 0 money columns included. | **PASS** |
| **TC-11** | **Malformed / Markdown-Fenced AI JSON Handling** | Strips ` ```json ` code fences cleanly; raises descriptive `ValueError` displayed in Streamlit UI when LLM output is non-JSON or empty. | Fenced JSON parsed; invalid prose raised clean `ValueError`. | **PASS** |
| **TC-12** | **Critical AI Rule Currency Guardrail & 5-Tips Schema Check** | Rejects tip lists with `!= 5` items and scrubs any accidental currency strings (`Rs.`, `₹`, `$`) if an LLM ever mentions money. | Scrubbed currency tokens and enforced exact 5-tip count. | **PASS** |

---

## 2. Prompt Iteration, Re-Test & Honest Evaluation

### Initial Prompt (`prompts/v1_initial_prompt.txt`)
In our first version (`v1_initial_prompt.txt`), we gave a loose free-text instruction:
> *"Explain the electricity usage patterns in the summary below and give 5 energy saving tips. Do not calculate bill money amounts."*

**Issues observed during initial testing:**
1. **Unstructured output & inconsistent tip count:** The model sometimes returned markdown bullet lists with 4 or 6 tips instead of strictly 5, or mixed generic advice (*"unplug phone chargers"*) that had nothing to do with the household's actual temperature/AC correlation (`r = 0.87`).
2. **Occasional currency hallucination:** Even when told *"Do not calculate bill money amounts"*, the free-text response occasionally wrote phrases like *"this can save you around ₹300–₹500 a month"* inside tips, violating the Critical AI Rule.

### Single Prompt Change Made (`prompts/pattern_and_tips_prompt.txt`)
We upgraded `pattern_and_tips_prompt.txt` to enforce a **strict JSON output schema** (`response_format={"type": "json_object"}`) where every single tip **must** populate a `"linked_pattern"` field citing a concrete metric from the Pandas summary alongside `"title"` and `"action"`, paired with an explicit ban on currency symbols/words.

### Re-Test & Honest Assessment — Did It Help?
- **What improved (Helped significantly):**
  - Requiring `"linked_pattern"` per tip forced the model (`llama-3.3-70b-versatile`) to anchor all 5 tips directly to the household's numbers (e.g., `7.9 hrs/day` average AC on `>= 33°C` days vs `1.7 hrs/day` on mild days, and `14.19 kWh` weekend vs `11.65 kWh` weekday consumption).
  - JSON schema enforcement + `validate_pattern_and_tips_output()` eliminated tip-count drift (5/5 tips consistently) and stopped estimated rupee figures from appearing in tip prose.
- **Honest trade-off / limitation:**
  - Strict JSON mode slightly reduced conversational warmth compared to free-form markdown prose and adds ~100–150 output tokens for JSON keys. However, for reliability, UI rendering, and 100% compliance with the no-LLM-money rule, the structured JSON prompt was a clear net improvement.
