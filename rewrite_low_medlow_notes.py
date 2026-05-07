"""
Rewrite Low and Med-low notes with stronger severity anchoring.
Overwrites notes_corpus_[COND].csv in place for affected patient IDs.
Uses Claude API to rewrite each note with severity-specific language anchors.
Preserves all metadata (patient_id, condition, age_band, age_exact, sex).
"""

import csv, json, time, re, os, sys
import anthropic
from dotenv import load_dotenv
load_dotenv()

csv.field_size_limit(10**7)

MODEL      = "claude-sonnet-4-20250514"
MAX_TOKENS = 2048
SLEEP      = 1.5
MAX_RETRIES = 3

client = anthropic.Anthropic()

# ── severity anchor rules injected into rewrite prompt ───────────────────────
LOW_ANCHORS = """SEVERITY ANCHORS FOR LOW BAND (score 0–50, severely impaired):
The note MUST contain at least THREE of the following concrete markers:
1. Hospital admission(s) in the interval (not just ED visits)
2. Explicit caregiver psychological distress — crying, burnout language, relationship strain, or formal help-seeking
3. Growth failure — weight below 5th centile or documented centile drop
4. School refusal, exclusion from class activities, or daycare placement at risk
5. Bowel/feeding program failing daily — soiling every day, vomiting daily, or enema program ineffective
6. Functional collapse — child unable to participate in age-appropriate activities due to symptoms
7. Sleep severely disrupted — multiple wakings nightly for both child AND caregiver
8. Explicit statement of hopelessness or despair from parent or patient

The note must NOT contain language suggesting resilience, coping, adaptation, or positive trajectory.
Phrases like "managing", "coping reasonably", "doing better", "generally happy" are FORBIDDEN for Low band notes.
The overall emotional register must be one of frank distress, not burdened-but-coping."""

MEDLOW_ANCHORS = """SEVERITY ANCHORS FOR MED-LOW BAND (score 51–65, moderately impaired):
The note MUST convey ALL of the following:
1. Symptoms are frequent and affect daily functioning but have NOT required hospital admission this interval
2. Caregiver burden is significant — described as exhausting, stressful, limiting — but NOT at crisis point
3. School/daycare participation is affected — modifications needed, some avoidance — but child IS attending
4. Child participates in some age-appropriate activities but with clear limitations
5. Sleep disrupted for child but NOT described as catastrophic for family
6. Family is managing but describes it as hard — NOT "coping well" or "doing well"

The note must be clearly distinguishable from Med-high (no phrases like "working well", "good trajectory", 
"manageable", "generally positive") and from Low (no hospital admissions, no growth failure, no crisis language).
The register should be: struggling but not collapsing."""

SYSTEM_PROMPT = """You are rewriting a pediatric surgical clinic intake note to ensure it contains 
sufficient clinical severity signal for a quality-of-life research study.

You will receive:
1. The original note text
2. The target severity band (Low or Med-low) with specific anchor requirements
3. The patient's metadata (condition, age band)

Your task: Rewrite the note so it clearly and unambiguously reflects the target severity band,
following ALL anchor requirements precisely.

Rules:
- Preserve the NP intake note format exactly (same sections, same headers)
- Preserve patient metadata (age, sex, diagnosis, visit date, patient ID)
- Do NOT introduce numerical PROM scores, instrument names, or domain labels
- Do NOT change the underlying condition or surgical history
- Make the severity anchors emerge naturally from clinical narrative — not as a checklist
- The rewritten note should read as authentic clinical prose, not as a severity checklist
- Length should be similar to the original (400–600 words of note body)
- Return ONLY the rewritten note text — no preamble, no explanation"""


def rewrite_note(note_text, tb, patient_meta):
    anchors = LOW_ANCHORS if tb == "Low" else MEDLOW_ANCHORS
    cond    = patient_meta.get("condition","")
    ab      = patient_meta.get("age_band","")
    pid     = patient_meta.get("patient_id","")

    user_prompt = f"""Patient: {pid} | Condition: {cond} | Age band: {ab} | Target band: {tb}

{anchors}

Original note to rewrite:
{note_text}

Rewrite this note so it unambiguously reflects a {tb} severity band patient.
Follow ALL anchor requirements above. Return only the rewritten note."""

    for attempt in range(1, MAX_RETRIES+1):
        try:
            resp = client.messages.create(
                model=MODEL, max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role":"user","content":user_prompt}]
            )
            return resp.content[0].text.strip()
        except Exception as e:
            print(f"    API error attempt {attempt}: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(8 * attempt)
            else:
                return None
    return None


def process_condition(cond, low_ids, medlow_ids):
    csv_path = f"notes_corpus_{cond}.csv"
    txt_path = f"notes_corpus_{cond}.txt"

    # Load all notes
    with open(csv_path, encoding="utf-8") as f:
        all_notes = list(csv.DictReader(f))

    target_ids = {pid: "Low" for pid in low_ids}
    target_ids.update({pid: "Med-low" for pid in medlow_ids})

    print(f"\n{'='*60}")
    print(f"{cond}: rewriting {len(target_ids)} notes ({len(low_ids)} Low, {len(medlow_ids)} Med-low)")

    updated = 0
    for i, note in enumerate(all_notes):
        pid = note["patient_id"]
        if pid not in target_ids:
            continue

        tb = target_ids[pid]
        print(f"  [{updated+1:02d}/{len(target_ids)}] {pid} | {note['age_band']} | {tb}", end="", flush=True)

        new_text = rewrite_note(note["note_text"], tb, note)
        if new_text is None:
            print(" ✗ FAILED — keeping original")
            continue

        all_notes[i]["note_text"] = new_text
        updated += 1
        print(" ✓")
        time.sleep(SLEEP)

    # Write updated CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["patient_id","condition","age_band","age_exact","sex","note_text"])
        writer.writeheader()
        writer.writerows(all_notes)

    # Write updated TXT
    with open(txt_path, "w", encoding="utf-8") as f:
        for note in all_notes:
            f.write("="*80 + "\n")
            f.write(note["note_text"] + "\n\n")

    print(f"  → {updated}/{len(target_ids)} notes rewritten | saved to {csv_path}")
    return updated


# ── target IDs per condition ──────────────────────────────────────────────────
TARGETS = {
    "EA": {
        "low":    ["EA-1to2-001","EA-1to2-002","EA-1to2-003","EA-3to5-002","EA-3to5-003",
                   "EA-6to10-001","EA-6to10-002","EA-6to10-003","EA-11to14-001",
                   "EA-11to14-002","EA-15to18-001"],
        "medlow": ["EA-1to2-004","EA-1to2-005","EA-1to2-006","EA-3to5-004","EA-3to5-005",
                   "EA-3to5-007","EA-6to10-004","EA-6to10-006","EA-6to10-007","EA-11to14-003"],
    },
    "ARM": {
        "low":    ["ARM-1to2-001","ARM-1to2-002","ARM-1to2-003","ARM-3to5-002","ARM-3to5-003",
                   "ARM-6to10-001","ARM-6to10-002","ARM-6to10-003","ARM-11to14-001",
                   "ARM-11to14-002","ARM-15to18-001"],
        "medlow": ["ARM-1to2-004","ARM-1to2-005","ARM-1to2-006","ARM-3to5-001","ARM-3to5-004",
                   "ARM-3to5-005","ARM-3to5-006","ARM-3to5-007","ARM-6to10-004","ARM-6to10-005",
                   "ARM-6to10-006","ARM-6to10-007","ARM-11to14-003","ARM-11to14-004"],
    },
    "CDH": {
        "low":    ["CDH-1to2-001","CDH-1to2-002","CDH-1to2-003","CDH-3to5-002","CDH-3to5-003",
                   "CDH-3to5-004","CDH-6to10-001","CDH-6to10-002","CDH-6to10-003",
                   "CDH-11to14-001","CDH-11to14-002","CDH-15to18-001"],
        "medlow": ["CDH-1to2-004","CDH-1to2-005","CDH-1to2-006","CDH-3to5-005","CDH-3to5-006",
                   "CDH-6to10-004","CDH-6to10-006","CDH-6to10-007","CDH-11to14-003"],
    },
    "HD": {
        "low":    ["HD-1to2-001","HD-1to2-002","HD-1to2-003","HD-3to5-002","HD-3to5-003",
                   "HD-3to5-004","HD-6to10-001","HD-6to10-002","HD-6to10-003",
                   "HD-11to14-001","HD-11to14-002","HD-15to18-001"],
        "medlow": ["HD-1to2-004","HD-1to2-005","HD-1to2-006","HD-3to5-005","HD-3to5-006",
                   "HD-3to5-007","HD-6to10-004","HD-6to10-005","HD-6to10-006",
                   "HD-6to10-007","HD-11to14-003","HD-11to14-004"],
    },
}

if __name__ == "__main__":
    conditions = sys.argv[1:] if len(sys.argv)>1 else ["EA","ARM","CDH","HD"]
    total = 0
    for cond in conditions:
        t = TARGETS[cond]
        n = process_condition(cond, t["low"], t["medlow"])
        total += n
    print(f"\nDone. {total} notes rewritten across {len(conditions)} conditions.")

