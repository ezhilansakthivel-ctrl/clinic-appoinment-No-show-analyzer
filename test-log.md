# Test Log

| # | Test input | Expected | Result | Pass/Fail |
|---|------------|----------|--------|-----------|
| 1 | Valid sample file (tick "Use sample data", 200 rows) | Preview, metrics, tables, charts and heatmap show; no errors; AI button works | | |
| 2 | Empty file (0 bytes, or header only) | st.error "The file is empty."; app stops | | |
| 3 | Wrong columns (e.g. `no_show` column renamed or removed) | st.error listing the missing column(s); app stops | | |
| 4 | Invalid Yes/No values (`no_show` = "Maybe", `sms_sent` = "Y") | st.error naming the column and bad values; app stops | | |
| 5 | Non-numeric `days_booked_ahead` ("abc"); also try -3 | st.error about non-numeric / negative values; app stops | | |
| 6 | Valid file with fewer than 150 rows (e.g. 60) | st.warning about small sample; app continues | | |
| 7 | Slot with no appointments (Sunday Evening in sample data) | Heatmap cell shows grey "No appts", not 0%; table rate shows "No appts" | | |
| 8 | Template longer than 160 characters (temporarily make `call_groq` return a 200-char template) | One retry to shorten; if still long, shown in red with "Too long", not shown as valid | | |
| 9 | AI text with a medical word (temporarily make `call_groq` return "treatment" in a pattern) | One retry; if still present, st.warning and no AI text shown | | |
| 10 | Missing API key (unset GROQ_API_KEY, no secrets) | st.error "GROQ_API_KEY is missing"; app stops, no crash | | |
| 11 | Invalid JSON from AI (temporarily make `call_groq` return "Sorry, here you go") | st.error "The AI did not return valid JSON."; no crash | | |
| 12 | Groq API error (use a wrong API key; then disconnect the internet) | Clear st.error for auth / connection; app keeps working | | |

## Prompt change (ONE) and re-test

- **Before** (prompt wording / observed problem):

- **After** (the single change made):

- **Did it help?** (honest answer, with evidence, e.g. template lengths before vs after):

