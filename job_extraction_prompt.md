# Job Posting → JSON Extraction Prompt (v2 — aligned with jobs_data_REAL.csv)

Use this with Gemini / Claude / ChatGPT. Paste one raw job posting (Hebrew or English)
after the prompt. The output schema matches jobs_data_REAL.csv EXACTLY, so extracted
rows can be concatenated directly with the real aijobs.net survey data:

    df_real = pd.read_csv('jobs_data_REAL.csv')
    df_mine = pd.DataFrame(extracted_rows)           # from the LLM
    df_mine['source'] = 'collected_IL_posting'
    df_real['source'] = 'aijobs_survey'
    df = pd.concat([df_real, df_mine], ignore_index=True)

---

## PROMPT (copy from here)

You are a data extraction engine. I will give you a raw job posting (Hebrew or English).
Return ONLY a valid JSON object — no explanations, no markdown fences, no extra text.
Never invent values: if something is not stated, use null.

Schema (exact keys, exact allowed values):

{
  "work_year": 2026,                       // year of the posting
  "job_title": string,                     // real title, cleaned, in English
                                           // (translate Hebrew titles, e.g.
                                           //  "מהנדס/ת למידת מכונה" -> "Machine Learning Engineer")
  "experience_level": "EN" | "MI" | "SE" | "EX" | null,
      // EN=Entry/Junior, MI=Mid, SE=Senior, EX=Executive/Director
      // Hebrew hints: ג'וניור/מתחיל=EN, 2-4 שנות ניסיון=MI, בכיר/סיניור/5+ שנים=SE,
      //               מנהל/ראש קבוצה/סמנכ"ל=EX
  "seniority": 1 | 2 | 3 | 4 | null,       // same thing as a number: EN=1 MI=2 SE=3 EX=4
  "is_ai_role": 0 | 1,                     // 1 if the core of the role is ML / AI / GenAI /
                                           // LLM / Data Science / Computer Vision / NLP
  "remote": 0 | 1,                         // 1 only if FULLY remote
  "hybrid": 0 | 1,                         // 1 if hybrid (משרה היברידית)
  "company_size": "S" | "M" | "L" | null,  // S<50, M=50-250, L>250 employees (if inferable)
  "company_size_ord": 1 | 2 | 3 | null,    // S=1 M=2 L=3
  "region": "IL" | "North_America" | "Europe" | "South_Asia" | "Other",
  "company_location": string or null,      // ISO country code, e.g. "IL", "US"
  "employee_residence": string or null,    // usually same as company_location for postings
  "salary_in_usd": number or null
      // yearly salary in USD. Convert before filling:
      // - if a monthly ILS salary is given (common in Israel): monthly * 12 / 3.7
      // - if a range is given: use the midpoint
      // - state of no salary in posting -> null (do NOT estimate!)
}

Rules:
- Output must parse with json.loads() as-is.
- Do NOT guess salaries. A null salary row is still useful for other analyses.
- Hebrew vocabulary: "שנות ניסיון"=years of experience, "משרה מלאה"=full time,
  "עבודה מרחוק"=remote, "תואר ראשון"=BSc, "תואר שני"=MSc.

Job posting:
<<<PASTE POSTING HERE>>>

---

## Optional extra fields (your own enrichment — NOT in the survey data)

If you want the skills angle for the GenAI part of your course, ask the LLM to add
these keys too. They will be null/absent for the survey rows after concat — that is
fine, just analyze them on your collected subset only:

  "skill_python": 0|1, "skill_sql": 0|1, "skill_ml": 0|1,
  "skill_llm_genai": 0|1, "skill_cloud": 0|1, "skill_management": 0|1,
  "years_experience_required": number|null,
  "education_level": 0|1|2|3|null    // 0=none, 1=BSc, 2=MSc, 3=PhD

## Quality-control step (report this in your project!)

1. Extract all postings with the LLM.
2. Randomly sample ~10% of the extracted rows.
3. Manually compare each sampled row against the original posting.
4. Report the per-field error rate (e.g., "seniority wrong in 2/30 samples").

## Notes for the merge analysis

- Add the 'source' column (survey vs collected) and compare the two groups —
  do Israeli posted salaries match what the survey's IL rows report?
- Remember the exchange rate you used (3.7 ILS/USD here — update it and note the date).
- Salary conversions: Israeli postings quote MONTHLY gross ILS; the survey is YEARLY USD.
  Getting this wrong by 12x is the most common bug in this kind of merge. Sanity-check
  that your converted values land in a plausible 40K-250K USD/year range.
