# generate_sample.py - run once: python generate_sample.py
# Writes data/appointments.csv with 200 synthetic rows (no real patient data).
import os
import random

import pandas as pd

random.seed(42)

DEPARTMENTS = ["General", "Dental", "Eye Care", "Paediatrics", "Physio"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEEKDAY_WEIGHTS = [20, 20, 18, 18, 16, 6, 2]
SLOTS = ["Morning", "Afternoon", "Evening"]
SLOT_WEIGHTS = [45, 35, 20]
EMPTY_COMBOS = {("Sunday", "Evening"), ("Saturday", "Evening")}  # guaranteed no appointments

rows = []
for i in range(1, 201):
    while True:
        day = random.choices(WEEKDAYS, WEEKDAY_WEIGHTS)[0]
        slot = random.choices(SLOTS, SLOT_WEIGHTS)[0]
        if (day, slot) not in EMPTY_COMBOS:
            break
    lead = random.choice([random.randint(0, 3), random.randint(4, 7),
                          random.randint(8, 14), random.randint(15, 30)])
    sms = "Yes" if random.random() < 0.65 else "No"

    # Realistic patterns: Monday, Evening, long lead times and no SMS raise no-shows
    p = 0.08
    if day == "Monday":
        p += 0.12
    if slot == "Evening":
        p += 0.12
    if lead >= 15:
        p += 0.18
    elif lead >= 8:
        p += 0.06
    if sms == "No":
        p += 0.12
    no_show = "Yes" if random.random() < min(p, 0.9) else "No"

    rows.append({"appointment_id": f"APT{i:04d}", "department": random.choice(DEPARTMENTS),
                 "weekday": day, "time_slot": slot, "days_booked_ahead": lead,
                 "sms_sent": sms, "no_show": no_show})

os.makedirs("sample_data", exist_ok=True)
pd.DataFrame(rows).to_csv("sample_data/appointments.csv", index=False)
print("Wrote data/appointments.csv with", len(rows), "rows")
