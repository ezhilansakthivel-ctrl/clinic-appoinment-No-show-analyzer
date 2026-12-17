# app.py - Clinic Appointment No-Show Analyzer (Streamlit + Pandas + Groq)
import json
import os

import groq
import pandas as pd
import streamlit as st
from groq import Groq
import os, subprocess, sys

if not os.path.exists("sample_data/appointments.csv"):
    subprocess.run([sys.executable, "generate_sample.py"], check=True)

# ---------- Constants ----------
MODEL = "openai/gpt-oss-20b"
SAMPLE_PATH = "sample_data/appointments.csv"
REQUIRED_COLUMNS = ["appointment_id", "department", "weekday", "time_slot",
                    "days_booked_ahead", "sms_sent", "no_show"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
TIME_SLOTS = ["Morning", "Afternoon", "Evening"]
YES_NO = ["Yes", "No"]
LEAD_LABELS = ["0-3", "4-7", "8-14", "15+"]
MEDICAL_WORDS = ["diagnosis", "diagnose", "treatment", "treat", "medicine", "medication",
                 "prescription", "symptom", "disease", "illness", "infection", "therapy",
                 "cure", "condition", "surgery", "dose", "dosage", "drug", "pain"]

# Prompts (copy these into prompts/system_prompt.txt and prompts/user_prompt.txt)
SYSTEM_PROMPT = """
You are an operations analyst for a clinic front desk. You receive ONLY aggregated appointment statistics (no patient data).
Rules:
1. Do NOT give medical advice and never mention or imply any patient's health condition, diagnosis, treatment, medicine or symptoms. Talk only about scheduling and reminders.
2. Use only numbers that appear in the data provided. Never invent, estimate or calculate new figures.
3. Never include patient names or identifiers.
4. Reply with one valid JSON object only. No markdown, no extra text.
""".strip()

USER_PROMPT_TEMPLATE = """
Overall no-show rate: [OVERALL_RATE]% across [TOTAL_APPOINTMENTS] appointments.

Aggregated tables (computed by code; "appointments" = count, "no_show_rate_pct" = percent, null = no appointments):
[TABLES_JSON]

Task:
Return exactly one JSON object with these keys and nothing else:
{"patterns": ["..."], "templates": ["..."], "recommendations": ["..."]}

Rules:
- "patterns": 3 to 5 plain-language strings describing the top no-show patterns. Quote only figures that appear above. Mention the sample size when a group is small.
- "templates": exactly 3 friendly SMS reminder messages. Each must be strictly under 160 characters (aim for 140 or fewer). No patient names, no health details. You may use the placeholder {clinic_name} only if the message stays short. Invite the person to reply or call to reschedule if they cannot attend.
- "recommendations": 3 to 4 operational suggestions based on the figures, such as changing time slots, sending reminders earlier, shortening booking windows, or limiting overbooking in high-risk slots.
- Scheduling and reminders only. No medical advice and no mention of any health condition.
""".strip()


# ---------- Setup ----------
def get_api_key():
    # st.secrets may not exist locally, so wrap it in try/except
    key = None
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        key = None
    return key or os.getenv("GROQ_API_KEY")


# ---------- Data ----------
def load_data(uploaded_file, use_sample):
    """Return a raw DataFrame (all text), or None if nothing chosen."""
    if use_sample:
        if not os.path.exists(SAMPLE_PATH):
            raise FileNotFoundError(f"{SAMPLE_PATH} not found. Run generate_sample.py first.")
        return pd.read_csv(SAMPLE_PATH, dtype=str)
    if uploaded_file is None:
        return None
    return pd.read_csv(uploaded_file, dtype=str)


def validate(df):
    """Return (clean_df, errors, warnings). clean_df is None if errors exist."""
    if df is None or df.empty:
        return None, ["The file is empty."], []
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return None, [f"Missing required column(s): {', '.join(missing)}"], []
    df = df[REQUIRED_COLUMNS].copy()

    empty_cols = [c for c in REQUIRED_COLUMNS if df[c].isna().any()]
    if empty_cols:
        return None, [f"Empty cells found in: {', '.join(empty_cols)}"], []

    # Normalise text: strip (+ title-case for category columns)
    df["appointment_id"] = df["appointment_id"].astype(str).str.strip()
    for col in ["department", "weekday", "time_slot", "sms_sent", "no_show"]:
        df[col] = df[col].astype(str).str.strip().str.title()

    errors = []
    allowed = {"weekday": WEEKDAYS, "time_slot": TIME_SLOTS,
               "sms_sent": YES_NO, "no_show": YES_NO}
    for col, ok in allowed.items():
        bad = df.loc[~df[col].isin(ok), col].unique()
        if len(bad) > 0:
            errors.append(f"Invalid values in '{col}': {list(bad[:5])}. Allowed: {ok}")

    # days_booked_ahead must be a whole number >= 0
    num = pd.to_numeric(df["days_booked_ahead"], errors="coerce")
    if num.isna().any():
        errors.append("'days_booked_ahead' contains non-numeric values.")
    else:
        if (num < 0).any():
            errors.append("'days_booked_ahead' contains negative values.")
        if (num % 1 != 0).any():
            errors.append("'days_booked_ahead' must be whole numbers.")
    if errors:
        return None, errors, []

    df["days_booked_ahead"] = num.astype(int)
    warnings = []
    if len(df) < 150:
        warnings.append(f"Only {len(df)} rows (fewer than 150). Rates may be unreliable.")
    return df, [], warnings


# ---------- Calculations (pandas only) ----------
def rate_table(df, col, order):
    """Appointments, no-shows and no-show % per group, in a fixed order."""
    g = df.groupby(col)["flag"].agg(appointments="count", no_shows="sum").reindex(order)
    g["appointments"] = g["appointments"].fillna(0).astype(int)
    g["no_shows"] = g["no_shows"].fillna(0).astype(int)
    g["no_show_rate_pct"] = (g["no_shows"] / g["appointments"].where(g["appointments"] > 0) * 100).round(1)
    g.index.name = col
    return g


def compute_rates(df):
    """Return (overall_rate, tables dict, df). Groups with 0 appointments get NaN rate."""
    df = df.copy()
    df["flag"] = (df["no_show"] == "Yes").astype(int)
    df["lead_bucket"] = pd.cut(df["days_booked_ahead"], bins=[-1, 3, 7, 14, float("inf")],
                               labels=LEAD_LABELS).astype(str)
    overall = round(df["flag"].mean() * 100, 1)
    tables = {
        "by_weekday": rate_table(df, "weekday", WEEKDAYS),
        "by_time_slot": rate_table(df, "time_slot", TIME_SLOTS),
        "by_lead_time_days": rate_table(df, "lead_bucket", LEAD_LABELS),
        "by_sms_sent": rate_table(df, "sms_sent", YES_NO),
    }
    return overall, tables, df


def build_heatmap(df):
    """Return (styled table, rate pivot, count pivot). Uses manual colours, no matplotlib."""
    rate = df.pivot_table(index="weekday", columns="time_slot", values="flag",
                          aggfunc="mean").reindex(index=WEEKDAYS, columns=TIME_SLOTS) * 100
    count = df.pivot_table(index="weekday", columns="time_slot", values="flag",
                           aggfunc="count").reindex(index=WEEKDAYS, columns=TIME_SLOTS)
    count = count.fillna(0).astype(int)

    shown = pd.DataFrame("", index=WEEKDAYS, columns=TIME_SLOTS)
    for r in WEEKDAYS:
        for c in TIME_SLOTS:
            n = count.loc[r, c]
            shown.loc[r, c] = "No appts" if n == 0 else f"{rate.loc[r, c]:.0f}% (n={n})"

    def colour(_):
        css = pd.DataFrame("", index=WEEKDAYS, columns=TIME_SLOTS)
        for r in WEEKDAYS:
            for c in TIME_SLOTS:
                if count.loc[r, c] == 0:
                    css.loc[r, c] = "background-color:#d9d9d9;color:#555555"  # grey = no data
                else:
                    v = min(max(rate.loc[r, c], 0), 100)
                    shade = int(255 - 200 * v / 100)  # white -> red
                    css.loc[r, c] = f"background-color:rgb(255,{shade},{shade});color:#000000"
        return css

    return shown.style.apply(colour, axis=None), rate, count


def df_to_records(t):
    t = t.reset_index()
    t = t.astype(object).where(t.notna(), None)  # NaN -> null for valid JSON
    return t.to_dict("records")


def build_tables_json(tables, rate, count):
    """Aggregated data only. No IDs, no raw rows."""
    payload = {name: df_to_records(t) for name, t in tables.items()}
    cells, empty = [], []
    for r in WEEKDAYS:
        for c in TIME_SLOTS:
            if count.loc[r, c] == 0:
                empty.append(f"{r} {c}")
            else:
                cells.append({"weekday": r, "time_slot": c, "appointments": int(count.loc[r, c]),
                              "no_show_rate_pct": round(float(rate.loc[r, c]), 1)})
    payload["weekday_x_time_slot"] = cells
    payload["slots_with_no_appointments"] = empty
    return json.dumps(payload, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# ---------- AI ----------
def call_groq(client, messages):
    """One chat call. Falls back to no JSON mode if the model rejects it."""
    kwargs = dict(model=MODEL, messages=messages, temperature=0.3, max_tokens=2000)
    try:
        resp = client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
    except groq.BadRequestError:
        resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""


def parse_json(raw):
    """Parse JSON safely, stripping code fences."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    raise ValueError("The AI did not return valid JSON.")


def find_medical_words(text):
    """Return medical keywords found (word-start match, case-insensitive)."""
    clean = "".join(ch if ch.isalnum() else " " for ch in text.lower())
    return sorted({w for w in MEDICAL_WORDS for tok in clean.split() if tok.startswith(w)})


def validate_ai_output(data):
    """Return (structure_problems, medical_words_found, too_long_indexes)."""
    problems, medical, too_long = [], set(), []
    if not isinstance(data, dict):
        return ["Response is not a JSON object."], [], []
    rules = {"patterns": (3, 5), "templates": (3, 3), "recommendations": (3, 4)}
    for key, (lo, hi) in rules.items():
        items = data.get(key)
        if not isinstance(items, list) or not all(isinstance(x, str) and x.strip() for x in items):
            problems.append(f"'{key}' must be a list of non-empty strings.")
            continue
        if not lo <= len(items) <= hi:
            problems.append(f"'{key}' needs {lo}-{hi} items, got {len(items)}.")
        for text in items:
            medical.update(find_medical_words(text))
    templates = data.get("templates")
    if isinstance(templates, list) and len(templates) == 3 and all(isinstance(t, str) for t in templates):
        too_long = [i for i, t in enumerate(templates) if len(t) >= 160]
    return problems, sorted(medical), too_long


def run_analysis(client, user_prompt):
    """Call AI, validate, retry once where allowed. Returns a result dict."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}]
    raw = call_groq(client, messages)
    data = parse_json(raw)
    problems, medical, too_long = validate_ai_output(data)

    # Retry ONCE for wrong structure or medical words
    if problems or medical:
        fix = "Your previous reply was rejected."
        if problems:
            fix += " Problems: " + "; ".join(problems) + "."
        if medical:
            fix += " Remove these medical words and keep to scheduling only: " + ", ".join(medical) + "."
        fix += " Return the corrected JSON object only."
        messages += [{"role": "assistant", "content": raw}, {"role": "user", "content": fix}]
        raw = call_groq(client, messages)
        data = parse_json(raw)
        problems, medical, too_long = validate_ai_output(data)

    if problems:
        raise ValueError("AI response had the wrong structure: " + "; ".join(problems))
    if medical:
        return {"blocked": True, "medical": medical}

    # Retry ONCE for templates that are too long (shorten only those)
    if too_long:
        listing = "; ".join(f"index {i}: {data['templates'][i]}" for i in too_long)
        ask = ("These SMS templates are 160 characters or longer. Shorten ONLY these to under 140 characters "
               f"and keep the other templates unchanged: {listing}. Return the full JSON object again.")
        messages += [{"role": "assistant", "content": raw}, {"role": "user", "content": ask}]
        try:
            new = parse_json(call_groq(client, messages))
            new_t = new.get("templates", [])
            if isinstance(new_t, list) and len(new_t) == 3:
                for i in too_long:
                    if isinstance(new_t[i], str) and new_t[i].strip():
                        data["templates"][i] = new_t[i]
        except ValueError:
            pass  # keep originals; they stay flagged as too long
        problems, medical, too_long = validate_ai_output(data)
        if medical:
            return {"blocked": True, "medical": medical}

    return {"blocked": False, "data": data, "too_long": too_long}


# ---------- UI helpers ----------
def show_table(t):
    """Show a rate table; groups without appointments show 'No appts'."""
    st.dataframe(t.astype(object).where(t.notna(), "No appts"), use_container_width=True)


def show_chart(t):
    """Bar chart of no-show %. Numbered labels keep the logical order."""
    chart = t[["no_show_rate_pct"]].fillna(0).copy()
    chart.index = [f"{i + 1}. {name}" for i, name in enumerate(chart.index)]
    st.bar_chart(chart)


def show_ai_result(result):
    if result["blocked"]:
        st.warning("The AI text was blocked because it contained medical wording ("
                   + ", ".join(result["medical"]) + "). Please click 'Generate AI insights' again.")
        return
    data, too_long = result["data"], result["too_long"]

    st.subheader("AI summary: no-show patterns")
    for p in data["patterns"]:
        st.markdown(f"- {p}")

    st.subheader("Reminder SMS templates")
    for i, t in enumerate(data["templates"]):
        st.markdown(f"**Template {i + 1}**")
        if i in too_long:
            st.markdown(":red[**Too long**] - not a valid template, do not use")
            st.text(t)
            st.caption(f":red[{len(t)} / 160 characters]")
        else:
            st.code(t, language=None)
            st.caption(f":green[{len(t)} / 160 characters]")

    st.subheader("Operational recommendations")
    for r in data["recommendations"]:
        st.markdown(f"- {r}")


# ---------- Main app ----------
def main():
    st.set_page_config(page_title="No-Show Analyzer", page_icon="📅", layout="wide")
    st.title("📅 Clinic Appointment No-Show Analyzer")
    st.caption("Upload appointment history to see when appointments are missed, "
               "plus AI-written patterns, SMS reminders and scheduling suggestions.")
    st.sidebar.info("Synthetic data only. No real patient records.")

    api_key = get_api_key()
    if not api_key:
        st.error("GROQ_API_KEY is missing. Add it to .streamlit/secrets.toml, the app's Secrets "
                 "on Streamlit Cloud, or as an environment variable.")
        st.stop()

    # 1. Data source
    st.header("1. Data source")
    uploaded = st.file_uploader("Upload appointments.csv", type="csv")
    use_sample = st.checkbox("Use sample data")
    if use_sample and uploaded is not None:
        st.info("Sample data is ticked, so the uploaded file is ignored.")

    try:
        raw = load_data(uploaded, use_sample)
    except pd.errors.EmptyDataError:
        st.error("The file is empty.")
        st.stop()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    except Exception:
        st.error("The file could not be read. Please upload a valid CSV.")
        st.stop()
    if raw is None:
        st.info("Upload a CSV file or tick 'Use sample data' to begin.")
        st.stop()

    # 2. Preview
    st.header("2. Preview")
    st.dataframe(raw.head(20), use_container_width=True)

    # 3. Validation
    df, errors, warnings = validate(raw)
    if errors:
        for e in errors:
            st.error(e)
        st.stop()
    for w in warnings:
        st.warning(w)
    st.success(f"File is valid: {len(df)} appointments.")

    # 4. Metrics + tables
    overall, tables, df = compute_rates(df)
    st.header("3. No-show rates")
    c1, c2, c3 = st.columns(3)
    c1.metric("Overall no-show rate", f"{overall}%")
    c2.metric("Appointments", len(df))
    c3.metric("No-shows", int(df["flag"].sum()))

    titles = {"by_weekday": "By weekday", "by_time_slot": "By time slot",
              "by_lead_time_days": "By booking lead time (days)", "by_sms_sent": "By SMS sent"}
    for name, t in tables.items():
        st.subheader(titles[name])
        left, right = st.columns(2)
        with left:
            show_table(t)
        with right:
            show_chart(t)

    # 5. Heatmap
    st.header("4. Heatmap: weekday x time slot")
    styled, rate, count = build_heatmap(df)
    st.dataframe(styled, use_container_width=True)
    st.caption("Cell = no-show rate (n = appointments). Grey 'No appts' = no data for that slot. "
               "Small n means the rate is unreliable.")

    # 6. AI
    st.header("5. AI insights")
    user_prompt = (USER_PROMPT_TEMPLATE
                   .replace("[OVERALL_RATE]", str(overall))
                   .replace("[TOTAL_APPOINTMENTS]", str(len(df)))
                   .replace("[TABLES_JSON]", build_tables_json(tables, rate, count)))
    data_key = f"{len(df)}-{overall}-{int(df['flag'].sum())}"

    if st.button("Generate AI insights"):
        client = Groq(api_key=api_key)
        try:
            with st.spinner("Asking the AI (aggregated numbers only)..."):
                result = run_analysis(client, user_prompt)
            st.session_state["ai_result"] = result
            st.session_state["ai_key"] = data_key
        except groq.AuthenticationError:
            st.error("Groq rejected the API key. Check GROQ_API_KEY.")
        except groq.RateLimitError:
            st.error("Groq rate limit reached. Wait a minute and try again.")
        except groq.APIConnectionError:
            st.error("Could not reach Groq. Check your internet connection.")
        except groq.APIStatusError as e:
            st.error(f"Groq API error (status {e.status_code}). Please try again.")
        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Unexpected error: {e}")

    # Show saved result (only if it belongs to the current data)
    if st.session_state.get("ai_key") == data_key and "ai_result" in st.session_state:
        show_ai_result(st.session_state["ai_result"])
    else:
        st.info("Click 'Generate AI insights' to create the summary, SMS templates and recommendations.")


main()
