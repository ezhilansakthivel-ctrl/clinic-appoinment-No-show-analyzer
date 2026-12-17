# Clinic Appointment No-Show Analyzer

## Problem and dataset source
Clinics lose time and money when patients miss appointments. This app helps administrators see
when no-shows happen and get scheduling ideas.
- Dataset: synthetic data from `generate_sample.py` (200 rows). No real patient records.
- Columns: appointment_id, department, weekday, time_slot, days_booked_ahead, sms_sent, no_show.

## AI workflow and prompts
1. The CSV is validated and cleaned in code.
2. Pandas computes all counts and rates (weekday, time slot, lead time, SMS, heatmap).
3. Only the aggregated tables are sent to Groq in ONE call (no IDs, no raw rows).
4. The reply (patterns, 3 SMS templates, recommendations) is validated in code.
- Prompts: `prompts/system_prompt.txt` and `prompts/user_prompt.txt` (same text as in `app.py`).

## Model name used
`openai/gpt-oss-20b` (via the Groq API)

## Test results
See `test-log.md`. Summary: _(fill in, e.g. 12 of 12 passed)_

## Improvement and re-test
_(Describe the ONE prompt change, before / after results, and whether it helped.)_

## Responsible AI checks
- No medical advice or health conditions: stated in the system prompt and enforced by a keyword filter.
- No patient data sent to the AI: aggregated numbers only.
- All figures are calculated by pandas, never by the AI.
- SMS templates must be under 160 characters, checked in code.
- Small samples are visible (counts shown) and empty slots show "No appts".
- Synthetic data only.

## Live app link
_(Add your Streamlit Community Cloud URL here)_

## Run locally
```bash
pip install -r requirements.txt
python generate_sample.py
# Set the key (pick one):
export GROQ_API_KEY=your_key_here            # macOS/Linux (Windows: set GROQ_API_KEY=your_key_here)
# or create .streamlit/secrets.toml containing: GROQ_API_KEY = "your_key_here"
streamlit run app.py
```
Note: `.env.example` is a template only; the app does not read `.env` files, so export the variable or use secrets.toml.

## Deploy (add GROQ_API_KEY in app Secrets)
1. Push the project to GitHub (`data/appointments.csv` included, `.env` and `secrets.toml` excluded).
2. On Streamlit Community Cloud, create a new app pointing to `app.py`.
3. Open Settings, then Secrets, and add: `GROQ_API_KEY = "your_key_here"`
4. Deploy and paste the app URL in the "Live app link" section above.
