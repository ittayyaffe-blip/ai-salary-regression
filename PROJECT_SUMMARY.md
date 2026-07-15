# Project Summary — Predicting Tech & AI Job Salaries with Linear Regression

**Course:** AI for Developers, TLV University (supported by E&Y)
**Project type:** End-to-end ML pipeline — data sourcing, database creation, linear regression, interactive dashboard
**Companion exercise:** Housing-price linear regression (same methodology, new domain)

---

## 1. The goal

Build a linear regression model that predicts the salary of technology and AI positions
from job characteristics — the direct analogue of the course's housing exercise, where
apartment `price` was predicted from apartment features. Here, `salary` plays the role
of `price`, and job features (seniority, role type, region, company size) play the role
of square footage, condition, and waterfront.

## 2. Planning the database (the key design decisions)

The project began with the hardest question: **where does the target variable come from?**
Most Israeli job postings do not publish salaries, so three sourcing strategies were evaluated:

1. **Scraping job boards** (LinkedIn, Drushim, AllJobs) — rich features, but LinkedIn
   scraping violates its Terms of Service, and most postings lack the salary target.
2. **Job APIs** (Adzuna, JSearch) — legal and structured, but salary coverage is partial.
3. **A real, public salary survey** — the global AI/ML salary dataset collected by
   **aijobs.net** (2020–2025, ~151,000 records, public domain / CC0 license,
   distributed via GitHub: `foorilla/ai-jobs-net-salaries`).

**Decision:** use the real aijobs.net survey as the core database (real salaries, real
job titles such as Data Scientist, Machine Learning Engineer, AI Engineer, Research
Scientist), and keep a GenAI-powered collection pipeline as an extension for adding
Israeli postings.

## 3. Role of GenAI tools in the pipeline

An important early insight: LLMs (Gemini / Claude / ChatGPT / Perplexity) are **not data
sources** — asking them to "list job postings" produces hallucinations. Their correct
role is **unstructured → structured extraction**: pasting a raw job posting (Hebrew or
English) and receiving a clean JSON row.

For this, a fixed extraction prompt was engineered (`job_extraction_prompt.md`) that:
- outputs the exact schema of the main database, so extracted rows concatenate directly;
- forbids guessing (missing fields become `null`);
- handles Hebrew vocabulary and converts Israeli monthly-ILS salaries to yearly USD;
- includes a quality-control protocol: manually verify a random 10% of extracted rows
  and report the per-field error rate.

## 4. Building the database (data engineering)

From the raw 151,445 survey records, the project database was created with these steps
(all documented in the notebook):

1. Kept `work_year >= 2023` and full-time positions only.
2. **Feature engineering** — mapping raw columns to the housing-exercise structure:
   - `seniority` (ordinal 1–4: Entry→Executive), the analogue of `condition`;
   - `is_ai_role` (dummy 0/1), derived from keywords in the **real job title**
     (ML, AI, GenAI, LLM, Data Science, NLP, Computer Vision) — the analogue of `waterfront`;
   - `remote` / `hybrid` dummies from the survey's remote ratio;
   - `company_size_ord` (ordinal 1–3);
   - `region` (IL / North America / Europe / South Asia / Other), a nominal categorical.
3. Removed implausible salaries (outside $10K–$800K/year — survey junk entries).
4. Produced two files: `jobs_data_REAL.csv` (~4,650-row stratified sample used in the
   project) and `jobs_data_REAL_full.csv` (~148,600 rows for scale experiments).

## 5. Encoding (the step the exercise emphasizes)

- **Ordinal variables kept as numbers** (order is meaningful): `seniority`, `company_size_ord`, `work_year`.
- **Binary dummies kept as 0/1:** `is_ai_role`, `remote`, `hybrid`.
- **Nominal categorical one-hot encoded** with `pd.get_dummies(drop_first=True)` to avoid
  the dummy-variable trap: `region`.
- `job_title` (hundreds of unique values) was deliberately **not** one-hot encoded — too
  sparse for linear regression; its signal enters through the engineered `is_ai_role`.

## 6. The model and its evaluation

- **Model:** scikit-learn `LinearRegression`; 80/20 train/test split (`random_state=42`).
- **Target:** `salary_in_usd` (yearly).
- **Test-set metrics:** R² ≈ 0.24, RMSE ≈ $72K, MAE ≈ $54K.
- **Coefficient story (the economics of the model):** each seniority step adds ≈ $24K;
  AI roles carry a ≈ $14K premium over comparable non-AI roles; North America adds
  ≈ $73K versus Europe, all else equal.
- **Why R² is "only" 0.24 — and why that is the honest, correct finding:** real salaries
  vary enormously between people with identical observable features (specific company,
  negotiation, equity, individual skill). Housing has `sqft_living`, one feature that
  explains most of the price; salary data has no such dominant feature. Explaining this
  is more valuable than presenting a suspiciously perfect fit.

## 7. Prediction on a new observation

A realistic invented position — **Senior Machine Learning Engineer, Israel, hybrid,
mid-size company, 2025** — was fed to the model: predicted ≈ **$152K/year**
(≈ ₪47K/month at 3.7 ILS/USD). Sanity check against the data itself: the 165 real
Senior ML Engineers in the sample have a median of ≈ $171K, so the prediction is in a
plausible range. Caveat: the survey contains only ~15 Israeli rows, so the IL
coefficient carries wide uncertainty.

## 8. The dashboard (Streamlit)

The project was packaged as an interactive dashboard (`app.py`, run with
`streamlit run app.py`) with three tabs mirroring the exercise structure:

1. **Explore the data** — filters (region, seniority, AI/non-AI, free-text title
   search), KPI cards including a live AI-premium metric, distributions, boxplots,
   and a raw-record browser.
2. **Model performance** — R²/RMSE/MAE, predicted-vs-actual scatter, and a coefficient
   chart that visualizes what moves salary.
3. **Salary predictor** — interactive "new observation": choose features, get a
   predicted salary with a ±MAE error band, converted to monthly ILS, plus an automatic
   sanity check against similar real records (with a warning when few exist).

The model in the dashboard is identical to the notebook's (same features, split, seed),
so both report the same metrics. Filters affect exploration only; the model is a fixed,
cached artifact — the standard design.

## 9. Honest limitations

- Self-reported survey data (selection bias in who reports).
- Geographically skewed: ~94% North America; only ~15 Israeli records.
- No skills/education columns in the survey (they exist only in the extension pipeline).
- Posted/reported salaries are not identical to actual total compensation.
- Moderate explanatory power (R² ≈ 0.24) — expected for salary data, discussed above.

## 10. Future work

1. **The Israeli GenAI layer:** manually collect 30–50 current Israeli AI postings,
   extract them with the LLM prompt, merge via the shared schema (`source` column),
   and compare Israeli posted salaries with the survey's IL rows.
2. Log-transform the target (salary is right-skewed, like house prices) and compare R².
3. Group job titles into families (Engineer / Scientist / Analyst / Manager) and one-hot them.
4. Regularization (Ridge/Lasso) and training on the full 148K-row file.
5. Deploy the dashboard to Streamlit Community Cloud for a live submission URL.

## Project files

| File | Role |
|---|---|
| `jobs_salary_regression.ipynb` | Full modeling notebook (load → EDA → encode → fit → evaluate → predict) |
| `jobs_data_REAL.csv` | Project database (~4,650 real records, real titles) |
| `jobs_data_REAL_full.csv` | Full cleaned dataset (~148,600 records) |
| `job_extraction_prompt.md` | GenAI extraction prompt + merge protocol for Israeli postings |
| `app.py` | Streamlit dashboard (3 tabs: explore / model / predict) |

**Data attribution:** aijobs.net salary survey, public domain (CC0), via
github.com/foorilla/ai-jobs-net-salaries.
