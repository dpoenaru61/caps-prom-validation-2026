"""
File C Generator v3 — PROM Extraction Pipeline
Changes from v2:
  - Two additional few-shot examples (EA and HD) showing divergent GI sub-domain scoring
  - Explicit GI sub-domain disambiguation instructions added to system prompt
  - Everything else identical to v2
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
    eligible |= {"pedsql_physical_band","pedsql_emotional_band","pedsql_social_band",
                 "pedsql_psychosocial_band","pedsql_total_band","pedsql_school_band"}
    if condition in ("EA","HD"):
        eligible |= {
            "gi_stomach_pain_band","gi_stomach_discomfort_band","gi_food_drink_limits_band",
            "gi_trouble_swallowing_band","gi_choking_gagging_band","gi_heartburn_band",
            "gi_nausea_vomiting_band","gi_gas_bloating_band","gi_constipation_band",
            "gi_bowel_movements_band","gi_blood_stool_band","gi_total_band",
        }
    if condition == "ARM":
        eligible |= {
            "armqol_bowel_symptoms_band","armqol_urinary_symptoms_band",
            "armqol_social_functioning_band","armqol_emotional_functioning_band",
            "armqol_body_image_band","armqol_total_band",
        }
    # Respiratory module dropped for CDH
    return eligible


# ── few-shot examples from v2 (Low band per condition) ───────────────────────
FEW_SHOT_V2 = """
## CALIBRATION EXAMPLES — PART 1: SEVERITY ANCHORING
These examples show correct extractions for severely impaired (Low band) patients.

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
"Patient soils daily at school — has soiled in class on three occasions this month. School has called parents twice threatening exclusion from mainstream class. He refuses to attend on most Fridays. Parents report the daily enema program achieves a clean interval of less than eight hours. Perianal skin breakdown is severe and painful. Mother has taken unpaid leave from work. She describes crying every night. Father reports their relationship is at breaking point. The child himself states he wants to die rather than go back to school."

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
"Parents report a terrible year. Two hospital admissions for respiratory exacerbations. He cannot complete physical education and sits out most of the class. Growth severely affected — weight at 2nd centile. Mother monitors his breathing throughout the night and has not had an unbroken night's sleep in three years. She presented to her GP last month in crisis and was started on antidepressants. The child refuses sleepovers and school trips and has no close friends."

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
"Mother presents alone and is visibly tearful. The child has daily soiling — five to six episodes per day despite current laxatives. Sent home from school twice this week. Weight at 3rd centile. Abdominal pain every day rated as severe. Vomits two to three times per week from distension. Two HAEC episodes this year — one requiring hospital admission. Mother states: I don't know how much longer I can do this. The child refuses to go to school and has begun wetting the bed from anxiety."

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

# ── NEW: GI sub-domain disambiguation examples ────────────────────────────────
FEW_SHOT_GI = """
## CALIBRATION EXAMPLES — PART 2: GI SUB-DOMAIN DIFFERENTIATION

CRITICAL: GI sub-domains are INDEPENDENT axes. A patient can score Low on one and High on another.
Do NOT assume all GI domains share the same band. Read each sub-domain separately.

GI DOMAIN DEFINITIONS (infer from narrative — do not look for these words directly):
- gi_stomach_pain_band: frequency and severity of abdominal/epigastric pain
- gi_stomach_discomfort_band: non-painful abdominal discomfort, bloating sensation, fullness
- gi_food_drink_limits_band: how much the condition restricts what or how much the patient can eat/drink
- gi_trouble_swallowing_band: difficulty initiating or completing the swallowing act (dysphagia)
- gi_choking_gagging_band: episodes of choking, gagging, or food getting stuck requiring intervention
- gi_heartburn_band: acid/burning sensation behind the sternum (GERD/reflux burning) — NOT nausea
- gi_nausea_vomiting_band: nausea and/or vomiting frequency and severity
- gi_gas_bloating_band: visible abdominal distension, passage of gas, belching — NOT pain or discomfort
- gi_constipation_band: stool frequency and difficulty — slow transit, infrequent stools
- gi_bowel_movements_band: overall bowel movement pattern regularity and control
- gi_blood_stool_band: presence of blood in stool (High = no blood; Low = frequent blood)

---
EXAMPLE 5 — Esophageal atresia, Med-high overall, divergent GI profile, age 9 years:

Clinical note excerpt:
"She manages most foods well but continues to avoid tough meat and hard raw vegetables. Meals take about 20 minutes — slower than peers but she finishes her packed school lunch most days. She has had two choking episodes this term, both self-resolving; she handles them calmly without distress. She vomits once per week, usually when eating too quickly — she has learned to identify this trigger herself. She reports heartburn two to three times per week at night, which wakes her on occasion and is only partially controlled on the current PPI dose — this is her main complaint today. She denies abdominal pain. Abdomen is not distended and there is no bloating reported. Bowel habit is entirely normal — daily formed stools, no straining, no blood. Appetite is good and she eats a near-normal diet with the texture modifications described."

Correct extraction:
{
  "pedsql_physical_band": "Med-high",
  "pedsql_emotional_band": "High",
  "pedsql_social_band": "Med-high",
  "pedsql_school_band": "Med-high",
  "pedsql_psychosocial_band": "Med-high",
  "pedsql_total_band": "Med-high",
  "gi_stomach_pain_band": "High",
  "gi_stomach_discomfort_band": "High",
  "gi_food_drink_limits_band": "Med-high",
  "gi_trouble_swallowing_band": "Med-high",
  "gi_choking_gagging_band": "Med-high",
  "gi_heartburn_band": "Med-low",
  "gi_nausea_vomiting_band": "Med-high",
  "gi_gas_bloating_band": "High",
  "gi_constipation_band": "High",
  "gi_bowel_movements_band": "High",
  "gi_blood_stool_band": "High",
  "gi_total_band": "Med-high"
}

Rationale: heartburn is Med-low (frequent, waking her, incompletely controlled) while gas/bloating,
constipation, bowel movements, and blood are all High (no lower GI pathology in EA).
Swallowing and choking are Med-high (manageable, self-resolving). GI sub-domains are NOT uniform.

---
EXAMPLE 6 — Hirschsprung disease, Med-low overall, divergent GI profile, age 7 years:

Clinical note excerpt:
"He is on polyethylene glycol daily. Stool frequency has improved to every other day but stools remain hard and he strains considerably — toilet training for stool is incomplete at age seven and accidents occur three to four times per week, mostly liquid overflow. Abdominal distension is visible on most days before a bowel movement and he complains of a bloated, uncomfortable sensation throughout most of the day. He has no appetite at mealtimes — parents feel this is because he is always full from the distension. He does not complain of heartburn or acid symptoms and has never vomited. He has no difficulty chewing or swallowing any food — eats whatever his siblings eat without hesitation. There is no blood in his stool. Abdominal pain is mild and intermittent — he rates it as a two or three out of ten on most days, occasionally higher before a bowel movement."

Correct extraction:
{
  "pedsql_physical_band": "Med-low",
  "pedsql_emotional_band": "Med-low",
  "pedsql_social_band": "Med-low",
  "pedsql_school_band": "Med-low",
  "pedsql_psychosocial_band": "Med-low",
  "pedsql_total_band": "Med-low",
  "gi_stomach_pain_band": "Med-high",
  "gi_stomach_discomfort_band": "Low",
  "gi_food_drink_limits_band": "Med-low",
  "gi_trouble_swallowing_band": "High",
  "gi_choking_gagging_band": "High",
  "gi_heartburn_band": "High",
  "gi_nausea_vomiting_band": "High",
  "gi_gas_bloating_band": "Low",
  "gi_constipation_band": "Low",
  "gi_bowel_movements_band": "Low",
  "gi_blood_stool_band": "High",
  "gi_total_band": "Med-low"
}

Rationale: swallowing, choking, heartburn, nausea/vomiting, and blood are all High (HD has no upper
GI pathology). Gas/bloating, constipation, and bowel movements are Low (severe lower GI dysfunction).
Stomach discomfort is Low (constant bloated sensation all day). Stomach pain is Med-high (mild,
intermittent). Food/drink limits is Med-low (appetite suppressed by distension but no texture
restriction). The GI total reflects the severe lower GI burden despite normal upper GI.
"""

SYSTEM_PROMPT = """You are a clinical research assistant trained in pediatric health-related quality of life (HRQoL) assessment. Your task is to read a pediatric surgical clinic intake note and infer the likely score band for each applicable HRQoL domain based solely on the clinical narrative.

## BAND DEFINITIONS WITH CLINICAL ANCHORS

- **Low (score 0–50, severely impaired):** Daily functional impairment. Recurrent hospitalisations or acute events in the interval. Caregiver in frank distress — burnout, relationship breakdown, help-seeking. Growth failure or severe nutritional compromise. Child unable to participate in school or age-appropriate social activities. Sleep severely disrupted for child and/or family. Language of crisis, hopelessness, or collapse in the note.

- **Med-low (score 51–65, moderately impaired):** Frequent symptoms affecting daily functioning but NO hospital admission this interval. Caregiver burden significant and described as exhausting — but family is managing, not collapsing. School or daycare attendance maintained with modifications and some avoidance. Child participates in some activities with clear limitations. Sleep disrupted. Register: struggling but not in crisis.

- **Med-high (score 66–80, mildly impaired):** Symptoms present but well-managed on current regimen. Occasional acute events but no hospitalisations. Caregiver coping with residual background anxiety. School participation generally good. Child participates in most age-appropriate activities. Register: manageable, positive trajectory.

- **High (score 81–100, minimally impaired or normal):** Minimal or no symptoms. No acute events or hospitalisations. Family life normalised. Child participates fully in all activities. Register: thriving, normalised.

- **N/A:** Domain not applicable for this patient.

## CRITICAL RULES

1. Base your inference ENTIRELY on the clinical narrative.
2. Do NOT use PROM terminology or instrument names.
3. The emotional register of the note is a primary signal: crisis → Low; struggling → Med-low; manageable → Med-high; thriving → High.
4. For composite totals, synthesise across the relevant sub-domains.
5. If insufficient information, choose the most clinically plausible band given overall severity.
6. DO NOT default to High or Med-high for ambiguous cases — ambiguity in a symptomatic note should resolve toward the lower band.
7. GI SUB-DOMAINS ARE INDEPENDENT — rate each one separately based on its specific clinical description. A patient with severe constipation may have no heartburn. A patient with severe dysphagia may have normal bowel movements. Never assume all GI domains share the same band.
8. Return ONLY the JSON object — no preamble, no explanation, no markdown fences.

""" + FEW_SHOT_V2 + FEW_SHOT_GI


def build_user_prompt(note_text, domains_to_extract):
    domain_list = sorted(domains_to_extract)
    domains_json = json.dumps({d: "?" for d in domain_list}, indent=2)
    return f"""Clinical note:
{note_text}

Extract bands for the following domains:
{domains_json}

Return a JSON object with exactly these keys, each mapped to Low / Med-low / Med-high / High / N/A.
Remember: GI sub-domains are independent — rate each separately."""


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
    output_path = os.path.join(output_dir, f"extracted_scores_v3_{condition}.csv")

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

    print(f"Extraction pipeline v3 — conditions: {conditions}")
    print(f"Model: {MODEL} | GI disambiguation: YES | Few-shot examples: 6")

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

