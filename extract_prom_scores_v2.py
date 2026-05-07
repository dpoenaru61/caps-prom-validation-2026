"""
File C Generator v2 — PROM Extraction Pipeline (improved)
Changes from v1:
  1. Band anchor vignettes added to system prompt
  2. Four few-shot examples (one Low per condition) embedded in system prompt
  3. Respiratory Module dropped for CDH entirely
  4. armqol_urinary_symptoms_band retained but flagged in analysis
"""

import csv, json, time, sys, os, re
import anthropic
from dotenv import load_dotenv
load_dotenv()

csv.field_size_limit(10**7)

MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 1024
SLEEP_BETWEEN_CALLS = 1.2
MAX_RETRIES = 3
RETRY_SLEEP = 8

BANDS = ["Low", "Med-low", "Med-high", "High", "N/A"]

ALL_COLUMNS = [
    "patient_id", "condition", "age_band", "age_exact", "sex",
    "pedsql_physical_band","pedsql_emotional_band","pedsql_social_band",
    "pedsql_school_band","pedsql_psychosocial_band","pedsql_total_band",
    "gi_stomach_pain_band","gi_stomach_discomfort_band","gi_food_drink_limits_band",
    "gi_trouble_swallowing_band","gi_choking_gagging_band","gi_heartburn_band",
    "gi_nausea_vomiting_band","gi_gas_bloating_band","gi_constipation_band",
    "gi_bowel_movements_band","gi_blood_stool_band",
    "armqol_bowel_symptoms_band","armqol_urinary_symptoms_band",
    "armqol_social_functioning_band","armqol_emotional_functioning_band",
    "armqol_body_image_band",
    "resp_coughing_band","resp_wheezing_band","resp_chest_tightness_band",
    "resp_exercise_tolerance_band","resp_shortness_breath_band",
    "resp_night_symptoms_band","resp_treatment_problems_band",
    "gi_total_band","armqol_total_band","resp_total_band",
]

def eligible_domains(condition, age_band):
    eligible = set()
    # PedsQL Generic Core — all patients
    eligible |= {"pedsql_physical_band","pedsql_emotional_band","pedsql_social_band",
                 "pedsql_psychosocial_band","pedsql_total_band","pedsql_school_band"}
    # GI Module — EA and HD only
    if condition in ("EA","HD"):
        eligible |= {
            "gi_stomach_pain_band","gi_stomach_discomfort_band","gi_food_drink_limits_band",
            "gi_trouble_swallowing_band","gi_choking_gagging_band","gi_heartburn_band",
            "gi_nausea_vomiting_band","gi_gas_bloating_band","gi_constipation_band",
            "gi_bowel_movements_band","gi_blood_stool_band","gi_total_band",
        }
    # ARM-QoL — ARM only
    if condition == "ARM":
        eligible |= {
            "armqol_bowel_symptoms_band","armqol_urinary_symptoms_band",
            "armqol_social_functioning_band","armqol_emotional_functioning_band",
            "armqol_body_image_band","armqol_total_band",
        }
    # Respiratory Module — DROPPED for CDH entirely (v2 change)
    # CDH uses Generic Core only across all age bands
    return eligible


# ── few-shot examples (one Low per condition) ─────────────────────────────────
# These are representative clinical summaries with correct extraction shown.
# They are embedded in the system prompt to anchor the Low band interpretation.

FEW_SHOT_EXAMPLES = """
## CALIBRATION EXAMPLES
The following examples show correct extractions for severely impaired (Low band) patients.
Study them carefully — they anchor what Low band looks like in clinical prose for each condition.

---
EXAMPLE 1 — Esophageal atresia, Low band, age 4 years:

Clinical note excerpt:
"Mother reports a devastating year. Two hospital admissions — aspiration pneumonia in June requiring 10 days IV antibiotics and oxygen, and an emergency dilation in October for near-complete stricture recurrence. Weight has fallen from the 8th to the 3rd centile. She accepts only smooth puréed foods; any lump causes immediate retching. Choking episodes occur daily, two requiring back blows this month. Vomiting occurs after every meal. Mother breaks down crying during the interview — she has not slept more than three consecutive hours in four months. Father has left the family home. She has cancelled all social plans for the past six months and describes herself as 'completely broken.' The child screams before every meal and has begun refusing the kitchen entirely."

Correct extraction:
{
  "pedsql_physical_band": "Low",
  "pedsql_emotional_band": "Low",
  "pedsql_social_band": "Low",
  "pedsql_school_band": "N/A",
  "pedsql_psychosocial_band": "Low",
  "pedsql_total_band": "Low",
  "gi_stomach_pain_band": "Low",
  "gi_stomach_discomfort_band": "Low",
  "gi_food_drink_limits_band": "Low",
  "gi_trouble_swallowing_band": "Low",
  "gi_choking_gagging_band": "Low",
  "gi_heartburn_band": "Low",
  "gi_nausea_vomiting_band": "Low",
  "gi_gas_bloating_band": "Med-high",
  "gi_constipation_band": "High",
  "gi_bowel_movements_band": "High",
  "gi_blood_stool_band": "High",
  "gi_total_band": "Low"
}

---
EXAMPLE 2 — Anorectal malformation, Low band, age 8 years:

Clinical note excerpt:
"Patient soils daily at school — has soiled in class on three occasions this month. School has called parents twice threatening exclusion from mainstream class. He refuses to attend on most Fridays, the day after the heaviest soiling episodes. Parents report the daily enema program achieves a clean interval of less than eight hours. Perianal skin breakdown is severe and painful — he cries during the procedure. Mother has taken unpaid leave from work to manage school pickup and emergencies. She describes crying every night. Father reports their relationship is 'at breaking point.' The child himself states he wants to die rather than go back to school. No psychological support has been accessed — family is on a 14-month waitlist."

Correct extraction:
{
  "pedsql_physical_band": "Low",
  "pedsql_emotional_band": "Low",
  "pedsql_social_band": "Low",
  "pedsql_school_band": "Low",
  "pedsql_psychosocial_band": "Low",
  "pedsql_total_band": "Low",
  "armqol_bowel_symptoms_band": "Low",
  "armqol_urinary_symptoms_band": "Med-high",
  "armqol_social_functioning_band": "Low",
  "armqol_emotional_functioning_band": "Low",
  "armqol_body_image_band": "Low",
  "armqol_total_band": "Low"
}

---
EXAMPLE 3 — Congenital diaphragmatic hernia, Low band, age 7 years:

Clinical note excerpt:
"Parents report a terrible year. Two hospital admissions for respiratory exacerbations — one requiring four days of IV bronchodilators and supplemental oxygen. He cannot complete a full session of physical education and sits out most of the class. He has been excluded from the school soccer team due to exercise intolerance. Growth is severely affected — weight at the 2nd centile, height at the 4th. Mother monitors his breathing throughout the night and has not had an unbroken night's sleep in three years. She presented to her own GP last month in crisis and was started on antidepressants. Father describes 'living in constant fear.' The child refuses sleepovers and school trips and has no close friends at present."

Correct extraction:
{
  "pedsql_physical_band": "Low",
  "pedsql_emotional_band": "Low",
  "pedsql_social_band": "Low",
  "pedsql_school_band": "Low",
  "pedsql_psychosocial_band": "Low",
  "pedsql_total_band": "Low"
}

---
EXAMPLE 4 — Hirschsprung disease, Low band, age 6 years:

Clinical note excerpt:
"Mother presents alone and is visibly tearful throughout the interview. The child has daily soiling — five to six episodes per day despite the current laxative regimen. He was sent home from school twice this week. The class teacher has complained formally. His weight has fallen to the 3rd centile due to appetite suppression from chronic abdominal distension. He has abdominal pain every day, rated by parents as severe. He vomits two to three times per week from distension. There have been two HAEC episodes this year — one requiring hospital admission with IV antibiotics and rectal irrigations. Mother states: 'I don't know how much longer I can do this. I haven't left the house socially in eight months.' The child himself refuses to go to school and has begun wetting the bed from anxiety."

Correct extraction:
{
  "pedsql_physical_band": "Low",
  "pedsql_emotional_band": "Low",
  "pedsql_social_band": "Low",
  "pedsql_school_band": "Low",
  "pedsql_psychosocial_band": "Low",
  "pedsql_total_band": "Low",
  "gi_stomach_pain_band": "Low",
  "gi_stomach_discomfort_band": "Low",
  "gi_food_drink_limits_band": "Low",
  "gi_trouble_swallowing_band": "High",
  "gi_choking_gagging_band": "High",
  "gi_heartburn_band": "Med-low",
  "gi_nausea_vomiting_band": "Low",
  "gi_gas_bloating_band": "Low",
  "gi_constipation_band": "Low",
  "gi_bowel_movements_band": "Low",
  "gi_blood_stool_band": "Med-low",
  "gi_total_band": "Low"
}
"""

# ── system prompt v2 — with band anchors + few-shot ──────────────────────────
SYSTEM_PROMPT = """You are a clinical research assistant trained in pediatric health-related quality of life (HRQoL) assessment. Your task is to read a pediatric surgical clinic intake note and infer the likely score band for each applicable HRQoL domain based solely on the clinical narrative.

## BAND DEFINITIONS WITH CLINICAL ANCHORS

- **Low (score 0–50, severely impaired):** Daily functional impairment. Recurrent hospitalisations or acute events in the interval. Caregiver in frank distress — burnout, relationship breakdown, help-seeking. Growth failure or severe nutritional compromise. Child unable to participate in school or age-appropriate social activities. Sleep severely disrupted for child and/or family. Language of crisis, hopelessness, or collapse in the note.

- **Med-low (score 51–65, moderately impaired):** Frequent symptoms affecting daily functioning but NO hospital admission this interval. Caregiver burden significant and described as exhausting — but family is managing, not collapsing. School or daycare attendance maintained with modifications and some avoidance. Child participates in some activities with clear limitations. Sleep disrupted. Register: struggling but not in crisis.

- **Med-high (score 66–80, mildly impaired):** Symptoms present but well-managed on current regimen. Occasional acute events — one GP visit, one mild exacerbation — but no hospitalisations. Caregiver coping with residual background anxiety. School or daycare participation generally good. Child participates in most age-appropriate activities. Register: manageable, positive trajectory.

- **High (score 81–100, minimally impaired or normal):** Minimal or no symptoms on current management. No acute events or hospitalisations. Family life normalised — parents describe feeling settled, confident, in control. Child participates fully in all activities including school, sports, social events. Register: thriving, normalised.

- **N/A:** Domain not applicable for this patient (wrong condition, age too young for school domain, etc.)

## CRITICAL RULES

1. Base your inference ENTIRELY on the clinical narrative — symptom frequency, functional impact, caregiver language, social and school participation, sleep, emotional wellbeing.
2. Do NOT use PROM terminology or instrument names — infer from clinical description only.
3. The emotional register of the note is a primary signal: crisis language → Low; struggling language → Med-low; manageable language → Med-high; normalised language → High.
4. For composite totals (gi_total, armqol_total, pedsql_psychosocial, pedsql_total), synthesise across the relevant sub-domains.
5. If a domain is listed as eligible but note provides insufficient information, choose the most clinically plausible band given overall severity.
6. DO NOT default to High or Med-high for ambiguous cases — ambiguity in a symptomatic note should resolve toward the lower band.
7. Return ONLY the JSON object — no preamble, no explanation, no markdown fences.

""" + FEW_SHOT_EXAMPLES


def build_user_prompt(note_text, domains_to_extract):
    domain_list = sorted(domains_to_extract)
    domains_json = json.dumps({d: "?" for d in domain_list}, indent=2)
    return f"""Clinical note:
{note_text}

Extract bands for the following domains:
{domains_json}

Return a JSON object with exactly these keys, each mapped to Low / Med-low / Med-high / High / N/A."""


def call_api(client, note_text, domains):
    user_prompt = build_user_prompt(note_text, domains)
    for attempt in range(1, MAX_RETRIES+1):
        try:
            response = client.messages.create(
                model=MODEL, max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role":"user","content":user_prompt}]
            )
            raw = response.content[0].text.strip()
            raw = re.sub(r'^```(?:json)?\s*','',raw)
            raw = re.sub(r'\s*```$','',raw)
            parsed = json.loads(raw)
            for k in domains:
                if k not in parsed:
                    raise ValueError(f"Missing key: {k}")
                if parsed[k] not in BANDS:
                    raise ValueError(f"Invalid band '{parsed[k]}' for '{k}'")
            return parsed
        except (json.JSONDecodeError, ValueError) as e:
            print(f"    Parse error attempt {attempt}: {e}")
            if attempt < MAX_RETRIES: time.sleep(RETRY_SLEEP)
            else: return {k: "EXTRACTION_FAILED" for k in domains}
        except Exception as e:
            print(f"    API error attempt {attempt}: {e}")
            if attempt < MAX_RETRIES: time.sleep(RETRY_SLEEP * attempt)
            else: return {k: "EXTRACTION_FAILED" for k in domains}
    return {k: "EXTRACTION_FAILED" for k in domains}


def build_row(patient_meta, extracted, eligible):
    row = {col: "N/A" for col in ALL_COLUMNS}
    row["patient_id"] = patient_meta["patient_id"]
    row["condition"]  = patient_meta["condition"]
    row["age_band"]   = patient_meta["age_band"]
    row["age_exact"]  = patient_meta["age_exact"]
    row["sex"]        = patient_meta["sex"]
    for col in ALL_COLUMNS:
        if col in eligible:
            row[col] = extracted.get(col, "EXTRACTION_FAILED")
    return row


def process_condition(condition, client, output_dir):
    input_path  = f"notes_corpus_{condition}.csv"
    output_path = os.path.join(output_dir, f"extracted_scores_v2_{condition}.csv")

    print(f"\n{'='*60}")
    print(f"Processing {condition}")

    with open(input_path, encoding="utf-8") as f:
        patients = list(csv.DictReader(f))
    print(f"  {len(patients)} notes loaded")

    processed_ids = set()
    if os.path.exists(output_path):
        with open(output_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                processed_ids.add(row["patient_id"])
        print(f"  {len(processed_ids)} already processed — resuming")

    mode = "a" if processed_ids else "w"
    with open(output_path, mode, newline="", encoding="utf-8") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=ALL_COLUMNS)
        if mode == "w":
            writer.writeheader()

        for i, patient in enumerate(patients):
            pid = patient["patient_id"]
            if pid in processed_ids:
                continue

            age_band  = patient["age_band"]
            note_text = patient["note_text"]
            eligible  = eligible_domains(condition, age_band)
            domains   = {col for col in ALL_COLUMNS
                         if col in eligible and col not in
                         ("patient_id","condition","age_band","age_exact","sex")}

            print(f"  [{i+1:02d}/{len(patients)}] {pid} | {age_band} | {len(domains)} domains",
                  end="", flush=True)

            extracted = call_api(client, note_text, domains)
            row = build_row(patient, extracted, eligible)
            writer.writerow(row)
            out_f.flush()

            failed = sum(1 for v in extracted.values() if v=="EXTRACTION_FAILED")
            print(f" {'✓' if failed==0 else f'✗ ({failed} failed)'}")
            time.sleep(SLEEP_BETWEEN_CALLS)

    print(f"  → Saved: {output_path}")
    return output_path


if __name__ == "__main__":
    client = anthropic.Anthropic()
    output_dir = "."
    conditions = sys.argv[1:] if len(sys.argv)>1 else ["EA","ARM","CDH","HD"]

    print(f"Extraction pipeline v2 — conditions: {conditions}")
    print(f"Model: {MODEL} | Few-shot: YES | Band anchors: YES | Resp module: DROPPED")

    output_files = []
    for condition in conditions:
        out = process_condition(condition, client, output_dir)
        output_files.append(out)

    print(f"\n{'='*60}")
    print("Extraction complete.")
    for f in output_files:
        with open(f, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        failed = sum(1 for row in rows for v in row.values() if v=="EXTRACTION_FAILED")
        print(f"  {os.path.basename(f)}: {len(rows)} rows | {failed} failed cells")

