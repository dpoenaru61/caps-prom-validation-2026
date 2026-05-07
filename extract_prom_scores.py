"""
File C Generator — PROM Extraction Pipeline
Reads notes_corpus_[CONDITION].csv (File A), sends each note to Claude API
with a structured extraction prompt, outputs extracted score bands to
extracted_scores_[CONDITION].csv (File C).

Column structure matches File B exactly — N/A prefilled for ineligible domains.
Output: one row per patient, one column per domain band.
"""

import csv, json, time, sys, os, re
import anthropic
from dotenv import load_dotenv
load_dotenv()

# ── constants ──────────────────────────────────────────────────────────────────
MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 1024
SLEEP_BETWEEN_CALLS = 1.2   # seconds — conservative rate-limit buffer
MAX_RETRIES = 3
RETRY_SLEEP = 8

BANDS = ["Low", "Med-low", "Med-high", "High", "N/A"]

# ── full column schema (matches File B) ───────────────────────────────────────
ALL_COLUMNS = [
    "patient_id", "condition", "age_band", "age_exact", "sex",
    # PedsQL Generic Core
    "pedsql_physical_band",
    "pedsql_emotional_band",
    "pedsql_social_band",
    "pedsql_school_band",
    "pedsql_psychosocial_band",
    "pedsql_total_band",
    # GI Module (EA and HD only)
    "gi_stomach_pain_band",
    "gi_stomach_discomfort_band",
    "gi_food_drink_limits_band",
    "gi_trouble_swallowing_band",
    "gi_choking_gagging_band",
    "gi_heartburn_band",
    "gi_nausea_vomiting_band",
    "gi_gas_bloating_band",
    "gi_constipation_band",
    "gi_bowel_movements_band",
    "gi_blood_stool_band",
    # ARM-QoL (ARM only)
    "armqol_bowel_symptoms_band",
    "armqol_urinary_symptoms_band",
    "armqol_social_functioning_band",
    "armqol_emotional_functioning_band",
    "armqol_body_image_band",
    # Respiratory Module (CDH ages 1-5 only)
    "resp_coughing_band",
    "resp_wheezing_band",
    "resp_chest_tightness_band",
    "resp_exercise_tolerance_band",
    "resp_shortness_breath_band",
    "resp_night_symptoms_band",
    "resp_treatment_problems_band",
    # Composite bands
    "gi_total_band",
    "armqol_total_band",
    "resp_total_band",
]

# ── domain eligibility by condition and age ───────────────────────────────────
def eligible_domains(condition, age_band):
    """Return set of domain keys that are extractable for this patient."""
    eligible = set()

    # PedsQL Generic Core — all patients; school domain only age 5+
    eligible |= {"pedsql_physical_band", "pedsql_emotional_band",
                 "pedsql_social_band", "pedsql_psychosocial_band", "pedsql_total_band"}
    if age_band not in ("1-2y", "3-5y"):
        eligible.add("pedsql_school_band")
    else:
        # 3-5y: school eligible only if age >= 5; we'll let extractor decide
        # conservatively include for 3-5y band and let N/A emerge naturally
        eligible.add("pedsql_school_band")

    # GI Module — EA and HD only
    if condition in ("EA", "HD"):
        eligible |= {
            "gi_stomach_pain_band", "gi_stomach_discomfort_band",
            "gi_food_drink_limits_band", "gi_trouble_swallowing_band",
            "gi_choking_gagging_band", "gi_heartburn_band",
            "gi_nausea_vomiting_band", "gi_gas_bloating_band",
            "gi_constipation_band", "gi_bowel_movements_band",
            "gi_blood_stool_band", "gi_total_band",
        }

    # ARM-QoL — ARM only
    if condition == "ARM":
        eligible |= {
            "armqol_bowel_symptoms_band", "armqol_urinary_symptoms_band",
            "armqol_social_functioning_band", "armqol_emotional_functioning_band",
            "armqol_body_image_band", "armqol_total_band",
        }

    # Respiratory Module — CDH, ages 1-2y and 3-5y only
    if condition == "CDH" and age_band in ("1-2y", "3-5y"):
        eligible |= {
            "resp_coughing_band", "resp_wheezing_band", "resp_chest_tightness_band",
            "resp_exercise_tolerance_band", "resp_shortness_breath_band",
            "resp_night_symptoms_band", "resp_treatment_problems_band",
            "resp_total_band",
        }

    return eligible


# ── extraction prompt ─────────────────────────────────────────────────────────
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


def build_user_prompt(note_text, domains_to_extract):
    domain_list = sorted(domains_to_extract)
    domains_json = json.dumps({d: "?" for d in domain_list}, indent=2)
    return f"""Clinical note:
{note_text}

Extract bands for the following domains:
{domains_json}

Return a JSON object with exactly these keys, each mapped to Low / Med-low / Med-high / High / N/A."""


# ── API call with retry ───────────────────────────────────────────────────────
def call_api(client, note_text, domains):
    user_prompt = build_user_prompt(note_text, domains)
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}]
            )
            raw = response.content[0].text.strip()
            # Strip markdown fences if present
            raw = re.sub(r'^```(?:json)?\s*', '', raw)
            raw = re.sub(r'\s*```$', '', raw)
            parsed = json.loads(raw)
            # Validate all keys present and values are valid bands
            for k in domains:
                if k not in parsed:
                    raise ValueError(f"Missing key: {k}")
                if parsed[k] not in BANDS:
                    raise ValueError(f"Invalid band value '{parsed[k]}' for key '{k}'")
            return parsed
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            print(f"    Parse error attempt {attempt}: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_SLEEP)
            else:
                print(f"    FAILED after {MAX_RETRIES} attempts — returning nulls")
                return {k: "EXTRACTION_FAILED" for k in domains}
        except Exception as e:
            print(f"    API error attempt {attempt}: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_SLEEP * attempt)
            else:
                return {k: "EXTRACTION_FAILED" for k in domains}
    return {k: "EXTRACTION_FAILED" for k in domains}


# ── build output row ──────────────────────────────────────────────────────────
def build_row(patient_meta, condition, extracted, eligible):
    row = {col: "N/A" for col in ALL_COLUMNS}
    # patient metadata
    row["patient_id"]  = patient_meta["patient_id"]
    row["condition"]   = patient_meta["condition"]
    row["age_band"]    = patient_meta["age_band"]
    row["age_exact"]   = patient_meta["age_exact"]
    row["sex"]         = patient_meta["sex"]
    # fill extracted values for eligible domains
    for col in ALL_COLUMNS:
        if col in eligible:
            row[col] = extracted.get(col, "EXTRACTION_FAILED")
    return row


# ── main processing loop ──────────────────────────────────────────────────────
def process_condition(condition, client, output_dir):
    input_path  = f"notes_corpus_{condition}.csv"
    output_path = os.path.join(output_dir, f"extracted_scores_{condition}.csv")

    print(f"\n{'='*60}")
    print(f"Processing {condition} ({input_path})")

    # Load File A
    with open(input_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        patients = list(reader)

    print(f"  {len(patients)} notes loaded")

    # Check for existing output (resume support)
    processed_ids = set()
    if os.path.exists(output_path):
        with open(output_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                processed_ids.add(row["patient_id"])
        print(f"  {len(processed_ids)} already processed — resuming")

    # Open output CSV (append mode if resuming)
    mode = "a" if processed_ids else "w"
    with open(output_path, mode, newline="", encoding="utf-8") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=ALL_COLUMNS)
        if mode == "w":
            writer.writeheader()

        for i, patient in enumerate(patients):
            pid = patient["patient_id"]
            if pid in processed_ids:
                continue

            age_band = patient["age_band"]
            note_text = patient["note_text"]

            eligible = eligible_domains(condition, age_band)
            domains_to_extract = {col for col in ALL_COLUMNS
                                   if col in eligible and col not in
                                   ("patient_id","condition","age_band","age_exact","sex")}

            print(f"  [{i+1:02d}/{len(patients)}] {pid} | {age_band} | {len(domains_to_extract)} domains", end="", flush=True)

            extracted = call_api(client, note_text, domains_to_extract)

            row = build_row(patient, condition, extracted, eligible)
            writer.writerow(row)
            out_f.flush()

            failed = sum(1 for v in extracted.values() if v == "EXTRACTION_FAILED")
            status = f" ✓" if failed == 0 else f" ✗ ({failed} failed)"
            print(status)

            time.sleep(SLEEP_BETWEEN_CALLS)

    print(f"  → Saved: {output_path}")
    return output_path


# ── entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from environment

    output_dir = "."
    conditions = sys.argv[1:] if len(sys.argv) > 1 else ["EA", "ARM", "CDH", "HD"]

    print(f"Extraction pipeline — conditions: {conditions}")
    print(f"Model: {MODEL}")
    print(f"Output dir: {output_dir}")

    output_files = []
    for condition in conditions:
        out = process_condition(condition, client, output_dir)
        output_files.append(out)

    print(f"\n{'='*60}")
    print("Extraction complete.")
    for f in output_files:
        # count successes
        with open(f, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        failed = sum(
            1 for row in rows
            for col, val in row.items()
            if val == "EXTRACTION_FAILED"
        )
        print(f"  {os.path.basename(f)}: {len(rows)} rows | {failed} failed cells")

