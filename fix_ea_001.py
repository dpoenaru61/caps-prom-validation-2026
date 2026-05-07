"""
Fix EA-1to2-001 — re-extracts the first EA note which was written
during a failed auth attempt and contains EXTRACTION_FAILED values.
Rewrites extracted_scores_EA.csv with the corrected row in place.
"""

import csv, json, time, re, sys, os
import anthropic
from dotenv import load_dotenv
load_dotenv()

csv.field_size_limit(10**7)

MODEL        = "claude-sonnet-4-20250514"
MAX_TOKENS   = 1024
TARGET_ID    = "EA-1to2-001"
SCORES_FILE  = "extracted_scores_EA.csv"
NOTES_FILE   = "notes_corpus_EA.csv"
BANDS        = ["Low", "Med-low", "Med-high", "High", "N/A"]

SYSTEM_PROMPT = """You are a clinical research assistant trained in pediatric health-related quality of life (HRQoL) assessment. Your task is to read a pediatric surgical clinic intake note and infer the likely score band for each applicable HRQoL domain based solely on the clinical narrative.

Score bands are defined as:
- Low: score 0–50 (severely impaired)
- Med-low: score 51–65 (moderately impaired)
- Med-high: score 66–80 (mildly impaired)
- High: score 81–100 (minimally impaired or normal)
- N/A: domain not applicable for this patient (wrong condition, age too young for school domain, etc.)

You will be given a structured JSON object specifying which domains to extract for this patient. Return ONLY a valid JSON object with exactly the keys provided, each mapped to one of: "Low", "Med-low", "Med-high", "High", or "N/A".

Rules:
1. Base your inference entirely on the clinical narrative — symptom severity, functional impact, caregiver burden, social participation, school functioning, emotional wellbeing.
2. Do not use PROM terminology or instrument names in your reasoning — infer from clinical description only.
3. For composite totals (gi_total, armqol_total, resp_total, pedsql_psychosocial, pedsql_total), synthesise across the relevant sub-domains you have already rated.
4. If a domain is listed as eligible but the note provides insufficient information to distinguish between bands, choose the most clinically plausible band given the overall severity of the presentation.
5. Return only the JSON object — no preamble, no explanation, no markdown fences."""

# Domains eligible for EA 1-2y
ELIGIBLE = {
    "pedsql_physical_band", "pedsql_emotional_band", "pedsql_social_band",
    "pedsql_school_band", "pedsql_psychosocial_band", "pedsql_total_band",
    "gi_stomach_pain_band", "gi_stomach_discomfort_band", "gi_food_drink_limits_band",
    "gi_trouble_swallowing_band", "gi_choking_gagging_band", "gi_heartburn_band",
    "gi_nausea_vomiting_band", "gi_gas_bloating_band", "gi_constipation_band",
    "gi_bowel_movements_band", "gi_blood_stool_band", "gi_total_band",
}

ALL_COLUMNS = [
    "patient_id", "condition", "age_band", "age_exact", "sex",
    "pedsql_physical_band", "pedsql_emotional_band", "pedsql_social_band",
    "pedsql_school_band", "pedsql_psychosocial_band", "pedsql_total_band",
    "gi_stomach_pain_band", "gi_stomach_discomfort_band", "gi_food_drink_limits_band",
    "gi_trouble_swallowing_band", "gi_choking_gagging_band", "gi_heartburn_band",
    "gi_nausea_vomiting_band", "gi_gas_bloating_band", "gi_constipation_band",
    "gi_bowel_movements_band", "gi_blood_stool_band",
    "armqol_bowel_symptoms_band", "armqol_urinary_symptoms_band",
    "armqol_social_functioning_band", "armqol_emotional_functioning_band",
    "armqol_body_image_band",
    "resp_coughing_band", "resp_wheezing_band", "resp_chest_tightness_band",
    "resp_exercise_tolerance_band", "resp_shortness_breath_band",
    "resp_night_symptoms_band", "resp_treatment_problems_band",
    "gi_total_band", "armqol_total_band", "resp_total_band",
]

# ── load note ─────────────────────────────────────────────────────────────────
note_text = None
note_meta = {}
with open(NOTES_FILE, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["patient_id"] == TARGET_ID:
            note_text = row["note_text"]
            note_meta = row
            break

if not note_text:
    print(f"ERROR: {TARGET_ID} not found in {NOTES_FILE}")
    sys.exit(1)

print(f"Note loaded: {TARGET_ID} | {note_meta['age_band']} | {note_meta['sex']}")

# ── check current state ───────────────────────────────────────────────────────
with open(SCORES_FILE, encoding="utf-8") as f:
    all_rows = list(csv.DictReader(f))

current = next((r for r in all_rows if r["patient_id"] == TARGET_ID), None)
if current:
    failed = [k for k, v in current.items() if v == "EXTRACTION_FAILED"]
    print(f"Current row has {len(failed)} EXTRACTION_FAILED cells: {failed}")
else:
    print("Row not found in scores file — will append.")

# ── re-extract ────────────────────────────────────────────────────────────────
client = anthropic.Anthropic()

domains_json = json.dumps({d: "?" for d in sorted(ELIGIBLE)}, indent=2)
user_prompt = f"""Clinical note:
{note_text}

Extract bands for the following domains:
{domains_json}

Return a JSON object with exactly these keys, each mapped to Low / Med-low / Med-high / High / N/A."""

print("Calling API...")
response = client.messages.create(
    model=MODEL,
    max_tokens=MAX_TOKENS,
    system=SYSTEM_PROMPT,
    messages=[{"role": "user", "content": user_prompt}]
)
raw = response.content[0].text.strip()
raw = re.sub(r'^```(?:json)?\s*', '', raw)
raw = re.sub(r'\s*```$', '', raw)
extracted = json.loads(raw)

# Validate
for k in ELIGIBLE:
    if k not in extracted:
        print(f"WARNING: missing key {k}")
    elif extracted[k] not in BANDS:
        print(f"WARNING: invalid value {extracted[k]} for {k}")

print("Extracted bands:")
for k, v in sorted(extracted.items()):
    print(f"  {k:<42} {v}")

# ── build corrected row ───────────────────────────────────────────────────────
new_row = {col: "N/A" for col in ALL_COLUMNS}
new_row.update({
    "patient_id": TARGET_ID,
    "condition":  note_meta["condition"],
    "age_band":   note_meta["age_band"],
    "age_exact":  note_meta["age_exact"],
    "sex":        note_meta["sex"],
})
for col in ALL_COLUMNS:
    if col in ELIGIBLE:
        new_row[col] = extracted.get(col, "EXTRACTION_FAILED")

# ── rewrite CSV with corrected row ────────────────────────────────────────────
updated_rows = []
replaced = False
for row in all_rows:
    if row["patient_id"] == TARGET_ID:
        updated_rows.append(new_row)
        replaced = True
    else:
        updated_rows.append(row)

if not replaced:
    updated_rows.insert(0, new_row)

with open(SCORES_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=ALL_COLUMNS)
    writer.writeheader()
    writer.writerows(updated_rows)

# Verify
with open(SCORES_FILE, encoding="utf-8") as f:
    check = list(csv.DictReader(f))
still_failed = sum(1 for r in check for v in r.values() if v == "EXTRACTION_FAILED")
print(f"\n✓ {SCORES_FILE} rewritten — {len(check)} rows | {still_failed} EXTRACTION_FAILED cells remaining")

