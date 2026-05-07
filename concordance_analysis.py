"""
Concordance Analysis — File B vs File C
Computes weighted Cohen's kappa per domain, per condition, and overall.
Also reports exact accuracy and sensitivity for Low-band patients.
Output: concordance_summary.csv, kappa_by_domain.csv, confusion_matrices.csv
"""

import csv, json, os, sys
from collections import defaultdict
import math

csv.field_size_limit(10**7)

# ── band ordinal mapping ──────────────────────────────────────────────────────
BAND_ORDER = {"Low": 0, "Med-low": 1, "Med-high": 2, "High": 3}
BAND_LABELS = ["Low", "Med-low", "Med-high", "High"]

# ── domain columns in File C (excluding metadata and N/A-only) ────────────────
DOMAIN_COLS = [
    # PedsQL Generic Core
    "pedsql_physical_band",
    "pedsql_emotional_band",
    "pedsql_social_band",
    "pedsql_school_band",
    "pedsql_psychosocial_band",
    "pedsql_total_band",
    # GI Module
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
    "gi_total_band",
    # ARM-QoL
    "armqol_bowel_symptoms_band",
    "armqol_urinary_symptoms_band",
    "armqol_social_functioning_band",
    "armqol_emotional_functioning_band",
    "armqol_body_image_band",
    "armqol_total_band",
    # Respiratory Module
    "resp_coughing_band",
    "resp_wheezing_band",
    "resp_chest_tightness_band",
    "resp_exercise_tolerance_band",
    "resp_shortness_breath_band",
    "resp_night_symptoms_band",
    "resp_treatment_problems_band",
    "resp_total_band",
]

# ── File B column name → File C column name mapping ───────────────────────────
# File B stores raw scores; band labels are in separate *_band columns
# We match File B's band fields to File C's extracted band fields.
FILEB_TO_FILEC = {
    # PedsQL
    "pedsql_physical_band":          "pedsql_physical_band",
    "pedsql_emotional_band":         "pedsql_emotional_band",
    "pedsql_social_band":            "pedsql_social_band",
    "pedsql_school_band":            "pedsql_school_band",
    "pedsql_psychosocial_band":      "pedsql_psychosocial_band",
    "pedsql_total_band":             "pedsql_total_band",
    # GI
    "gi_stomach_pain_band":          "gi_stomach_pain_band",
    "gi_stomach_discomfort_band":    "gi_stomach_discomfort_band",
    "gi_food_drink_limits_band":     "gi_food_drink_limits_band",
    "gi_trouble_swallowing_band":    "gi_trouble_swallowing_band",
    "gi_choking_gagging_band":       "gi_choking_gagging_band",
    "gi_heartburn_band":             "gi_heartburn_band",
    "gi_nausea_vomiting_band":       "gi_nausea_vomiting_band",
    "gi_gas_bloating_band":          "gi_gas_bloating_band",
    "gi_constipation_band":          "gi_constipation_band",
    "gi_bowel_movements_band":       "gi_bowel_movements_band",
    "gi_blood_stool_band":           "gi_blood_stool_band",
    "gi_total_band":                 "gi_total_band",
    # ARM-QoL
    "armqol_bowel_symptoms_band":    "armqol_bowel_symptoms_band",
    "armqol_urinary_symptoms_band":  "armqol_urinary_symptoms_band",
    "armqol_social_functioning_band":"armqol_social_functioning_band",
    "armqol_emotional_functioning_band":"armqol_emotional_functioning_band",
    "armqol_body_image_band":        "armqol_body_image_band",
    "armqol_total_band":             "armqol_total_band",
    # Respiratory
    "resp_coughing_band":            "resp_coughing_band",
    "resp_wheezing_band":            "resp_wheezing_band",
    "resp_chest_tightness_band":     "resp_chest_tightness_band",
    "resp_exercise_tolerance_band":  "resp_exercise_tolerance_band",
    "resp_shortness_breath_band":    "resp_shortness_breath_band",
    "resp_night_symptoms_band":      "resp_night_symptoms_band",
    "resp_treatment_problems_band":  "resp_treatment_problems_band",
    "resp_total_band":               "resp_total_band",
}

# File B band columns — need to reconstruct from raw scores
# File B stores e.g. pb (pedsql total band), psyb, tb etc.
# We need to derive bands from the numeric score columns in File B.
# Band thresholds: Low<=50, Med-low<=65, Med-high<=80, High<=100

def score_to_band(score_str):
    if score_str in ("N/A", "", None):
        return "N/A"
    try:
        s = float(score_str)
        if s <= 50: return "Low"
        if s <= 65: return "Med-low"
        if s <= 80: return "Med-high"
        return "High"
    except:
        return "N/A"

# Map File B numeric score columns → File C band column names
FILEB_SCORE_TO_BAND_COL = {
    "pedsql_physical":           "pedsql_physical_band",
    "pedsql_emotional":          "pedsql_emotional_band",
    "pedsql_social":             "pedsql_social_band",
    "pedsql_school":             "pedsql_school_band",
    "pedsql_psychosocial":       "pedsql_psychosocial_band",
    "pedsql_total":              "pedsql_total_band",
    # GI
    "gi_stomach_pain":           "gi_stomach_pain_band",
    "gi_stomach_discomfort":     "gi_stomach_discomfort_band",
    "gi_food_drink_limits":      "gi_food_drink_limits_band",
    "gi_trouble_swallowing":     "gi_trouble_swallowing_band",
    "gi_choking_gagging":        "gi_choking_gagging_band",
    "gi_heartburn":              "gi_heartburn_band",
    "gi_nausea_vomiting":        "gi_nausea_vomiting_band",
    "gi_gas_bloating":           "gi_gas_bloating_band",
    "gi_constipation":           "gi_constipation_band",
    "gi_bowel_movements":        "gi_bowel_movements_band",
    "gi_blood_stool":            "gi_blood_stool_band",
    "gi_total":                  "gi_total_band",
    # ARM-QoL
    "armqol_bowel_symptoms":     "armqol_bowel_symptoms_band",
    "armqol_urinary_symptoms":   "armqol_urinary_symptoms_band",
    "armqol_social_functioning": "armqol_social_functioning_band",
    "armqol_emotional_functioning":"armqol_emotional_functioning_band",
    "armqol_body_image":         "armqol_body_image_band",
    "armqol_total":              "armqol_total_band",
    # Respiratory
    "resp_coughing":             "resp_coughing_band",
    "resp_wheezing":             "resp_wheezing_band",
    "resp_chest_tightness":      "resp_chest_tightness_band",
    "resp_exercise_tolerance":   "resp_exercise_tolerance_band",
    "resp_shortness_breath":     "resp_shortness_breath_band",
    "resp_night_symptoms":       "resp_night_symptoms_band",
    "resp_treatment_problems":   "resp_treatment_problems_band",
    "resp_total":                "resp_total_band",
}

# ── weighted kappa ────────────────────────────────────────────────────────────
def weighted_kappa(pairs):
    """
    Linear weighted Cohen's kappa for ordinal 4-category scale.
    pairs: list of (true_band, pred_band) tuples, both in BAND_LABELS.
    Returns (kappa, n, po, pe) or None if insufficient data.
    """
    n = len(pairs)
    if n < 2:
        return None, n, None, None

    k = len(BAND_LABELS)
    # Weight matrix: linear weights w_ij = 1 - |i-j|/(k-1)
    W = [[1 - abs(i-j)/(k-1) for j in range(k)] for i in range(k)]

    # Observed and expected matrices
    O = [[0]*k for _ in range(k)]
    row_marginal = [0]*k
    col_marginal = [0]*k

    for (true, pred) in pairs:
        i = BAND_ORDER[true]
        j = BAND_ORDER[pred]
        O[i][j] += 1
        row_marginal[i] += 1
        col_marginal[j] += 1

    # Observed agreement
    po = sum(W[i][j] * O[i][j] for i in range(k) for j in range(k)) / n

    # Expected agreement
    pe = sum(W[i][j] * row_marginal[i] * col_marginal[j]
             for i in range(k) for j in range(k)) / (n * n)

    if pe >= 1.0:
        return 1.0, n, po, pe

    kappa = (po - pe) / (1 - pe)
    return round(kappa, 4), n, round(po, 4), round(pe, 4)


def kappa_interpretation(k):
    if k is None: return "insufficient data"
    if k < 0.00:  return "poor (< 0)"
    if k < 0.20:  return "slight"
    if k < 0.40:  return "fair"
    if k < 0.60:  return "moderate"
    if k < 0.80:  return "substantial"
    return "almost perfect"


# ── load and merge data ───────────────────────────────────────────────────────
conditions = ["EA", "ARM", "CDH", "HD"]

# Collect all paired observations: {band_col: [(true, pred), ...]}
domain_pairs = defaultdict(list)          # all conditions pooled
condition_pairs = defaultdict(list)       # {condition: [(true, pred, domain), ...]}
low_sensitivity = defaultdict(list)       # {band_col: [(true, pred)] for Low true}
patient_records = []                      # flat list for per-patient output

print("Loading and merging File B and File C...\n")

for cond in conditions:
    fileb_path = f"{cond}_FileB_groundtruth.csv"
    filec_path = f"extracted_scores_{cond}.csv"

    if not os.path.exists(fileb_path):
        print(f"  WARNING: {fileb_path} not found — skipping")
        continue
    if not os.path.exists(filec_path):
        print(f"  WARNING: {filec_path} not found — skipping")
        continue

    fileb = {r["id"]: r for r in csv.DictReader(open(fileb_path, encoding="utf-8"))}
    filec = {r["patient_id"]: r for r in csv.DictReader(open(filec_path, encoding="utf-8"))}

    matched = 0
    for pid, b_row in fileb.items():
        c_row = filec.get(pid)
        if not c_row:
            print(f"  WARNING: {pid} in File B but not File C")
            continue
        matched += 1

        for score_col, band_col in FILEB_SCORE_TO_BAND_COL.items():
            true_band = score_to_band(b_row.get(score_col, "N/A"))
            pred_band = c_row.get(band_col, "N/A")

            # Skip if either is N/A (ineligible domain for this patient)
            if true_band == "N/A" or pred_band == "N/A":
                continue
            # Skip if extraction failed
            if pred_band == "EXTRACTION_FAILED":
                continue
            # Skip if pred_band not in valid set
            if pred_band not in BAND_ORDER:
                continue

            pair = (true_band, pred_band)
            domain_pairs[band_col].append(pair)
            condition_pairs[cond].append((true_band, pred_band, band_col))

            if true_band == "Low":
                low_sensitivity[band_col].append(pair)

            patient_records.append({
                "patient_id": pid,
                "condition": cond,
                "age_band": b_row.get("age_band",""),
                "domain": band_col,
                "true_band": true_band,
                "pred_band": pred_band,
                "exact_match": int(true_band == pred_band),
                "adjacent": int(abs(BAND_ORDER[true_band] - BAND_ORDER[pred_band]) <= 1),
                "error_direction": (
                    "correct" if true_band == pred_band else
                    "over" if BAND_ORDER[pred_band] > BAND_ORDER[true_band] else
                    "under"
                ),
            })

    print(f"  {cond}: {matched} patients matched")


# ── kappa by domain ───────────────────────────────────────────────────────────
print("\nComputing weighted kappa by domain...")
domain_results = []

for band_col in DOMAIN_COLS:
    pairs = domain_pairs.get(band_col, [])
    kappa, n, po, pe = weighted_kappa(pairs)

    # exact accuracy
    exact = sum(1 for t,p in pairs if t==p) / n if n > 0 else None

    # Low sensitivity (recall for Low band)
    low_pairs = low_sensitivity.get(band_col, [])
    low_n = len(low_pairs)
    low_sens = sum(1 for t,p in low_pairs if p=="Low") / low_n if low_n > 0 else None

    # Confusion matrix counts
    conf = defaultdict(int)
    for t, p in pairs:
        conf[(t, p)] += 1

    domain_results.append({
        "domain": band_col,
        "n_pairs": n,
        "kappa": kappa if kappa is not None else "",
        "interpretation": kappa_interpretation(kappa),
        "exact_accuracy": round(exact, 4) if exact is not None else "",
        "low_n": low_n,
        "low_sensitivity": round(low_sens, 4) if low_sens is not None else "",
        "po": po if po is not None else "",
        "pe": pe if pe is not None else "",
    })

# ── kappa by condition ────────────────────────────────────────────────────────
print("Computing weighted kappa by condition...")
condition_results = []

for cond in conditions:
    pairs_all = [(t, p) for t, p, d in condition_pairs.get(cond, [])]
    kappa, n, po, pe = weighted_kappa(pairs_all)
    exact = sum(1 for t,p in pairs_all if t==p) / n if n > 0 else None
    low_pairs = [(t,p) for t,p in pairs_all if t=="Low"]
    low_n = len(low_pairs)
    low_sens = sum(1 for t,p in low_pairs if p=="Low") / low_n if low_n > 0 else None

    condition_results.append({
        "condition": cond,
        "n_pairs": n,
        "kappa": kappa if kappa is not None else "",
        "interpretation": kappa_interpretation(kappa),
        "exact_accuracy": round(exact, 4) if exact is not None else "",
        "low_n": low_n,
        "low_sensitivity": round(low_sens, 4) if low_sens is not None else "",
    })

# ── overall kappa ─────────────────────────────────────────────────────────────
all_pairs = [(t, p) for t, p, d in
             [item for sublist in condition_pairs.values() for item in sublist]]
overall_kappa, overall_n, overall_po, overall_pe = weighted_kappa(all_pairs)
overall_exact = sum(1 for t,p in all_pairs if t==p) / overall_n if overall_n > 0 else None
overall_low = [(t,p) for t,p in all_pairs if t=="Low"]
overall_low_sens = sum(1 for t,p in overall_low if p=="Low") / len(overall_low) if overall_low else None

# ── confusion matrix (pooled) ─────────────────────────────────────────────────
print("Building confusion matrices...")
conf_rows = []
conf_counts = defaultdict(int)
for t, p in all_pairs:
    conf_counts[(t, p)] += 1

for true_b in BAND_LABELS:
    row_total = sum(conf_counts[(true_b, p)] for p in BAND_LABELS)
    for pred_b in BAND_LABELS:
        n_cell = conf_counts[(true_b, pred_b)]
        conf_rows.append({
            "true_band": true_b,
            "pred_band": pred_b,
            "count": n_cell,
            "row_pct": round(n_cell / row_total, 4) if row_total > 0 else 0,
        })

# ── write outputs ─────────────────────────────────────────────────────────────
print("\nWriting output files...")

# 1. kappa_by_domain.csv
with open("kappa_by_domain.csv", "w", newline="", encoding="utf-8") as f:
    fields = ["domain","n_pairs","kappa","interpretation","exact_accuracy",
              "low_n","low_sensitivity","po","pe"]
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(sorted(domain_results, key=lambda x: float(x["kappa"]) if x["kappa"] != "" else -99))

# 2. kappa_by_condition.csv
with open("kappa_by_condition.csv", "w", newline="", encoding="utf-8") as f:
    fields = ["condition","n_pairs","kappa","interpretation","exact_accuracy",
              "low_n","low_sensitivity"]
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(condition_results)

# 3. confusion_matrix.csv (pooled across all conditions and domains)
with open("confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["true_band","pred_band","count","row_pct"])
    w.writeheader()
    w.writerows(conf_rows)

# 4. concordance_summary.csv (one row — top-line results for abstract)
with open("concordance_summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=[
        "total_pairs","overall_kappa","overall_interpretation",
        "overall_exact_accuracy","overall_low_sensitivity",
        "domains_substantial_or_better","domains_moderate",
        "domains_fair","domains_poor",
        "best_domain","best_domain_kappa",
        "worst_domain","worst_domain_kappa",
    ])
    w.writeheader()

    scored = [r for r in domain_results if r["kappa"] != ""]
    scored_sorted = sorted(scored, key=lambda x: float(x["kappa"]), reverse=True)

    def count_interp(label):
        return sum(1 for r in scored if label in r["interpretation"])

    w.writerow({
        "total_pairs": overall_n,
        "overall_kappa": overall_kappa,
        "overall_interpretation": kappa_interpretation(overall_kappa),
        "overall_exact_accuracy": round(overall_exact, 4) if overall_exact else "",
        "overall_low_sensitivity": round(overall_low_sens, 4) if overall_low_sens else "",
        "domains_substantial_or_better": sum(1 for r in scored
            if float(r["kappa"]) >= 0.60),
        "domains_moderate": sum(1 for r in scored
            if 0.40 <= float(r["kappa"]) < 0.60),
        "domains_fair": sum(1 for r in scored
            if 0.20 <= float(r["kappa"]) < 0.40),
        "domains_poor": sum(1 for r in scored
            if float(r["kappa"]) < 0.20),
        "best_domain": scored_sorted[0]["domain"] if scored_sorted else "",
        "best_domain_kappa": scored_sorted[0]["kappa"] if scored_sorted else "",
        "worst_domain": scored_sorted[-1]["domain"] if scored_sorted else "",
        "worst_domain_kappa": scored_sorted[-1]["kappa"] if scored_sorted else "",
    })

# 5. patient_level_concordance.csv (full detail — for supplementary)
with open("patient_level_concordance.csv", "w", newline="", encoding="utf-8") as f:
    fields = ["patient_id","condition","age_band","domain",
              "true_band","pred_band","exact_match","adjacent","error_direction"]
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(patient_records)

# ── print summary to console ──────────────────────────────────────────────────
print(f"\n{'='*60}")
print("CONCORDANCE ANALYSIS — SUMMARY")
print(f"{'='*60}")
print(f"Total paired observations:    {overall_n:,}")
print(f"Overall weighted kappa:       {overall_kappa} ({kappa_interpretation(overall_kappa)})")
print(f"Overall exact accuracy:       {overall_exact:.1%}" if overall_exact else "")
print(f"Low-band sensitivity:         {overall_low_sens:.1%}" if overall_low_sens else "")
print(f"\nDomain-level kappa distribution:")
print(f"  Substantial or better (≥0.60): {sum(1 for r in scored if float(r['kappa'])>=0.60)}")
print(f"  Moderate        (0.40–0.59):   {sum(1 for r in scored if 0.40<=float(r['kappa'])<0.60)}")
print(f"  Fair            (0.20–0.39):   {sum(1 for r in scored if 0.20<=float(r['kappa'])<0.40)}")
print(f"  Poor/slight     (< 0.20):      {sum(1 for r in scored if float(r['kappa'])<0.20)}")
print(f"\nBy condition:")
for r in condition_results:
    print(f"  {r['condition']:<6} κ={r['kappa']}  ({r['interpretation']})  "
          f"acc={float(r['exact_accuracy']):.1%}  low-sens={float(r['low_sensitivity']):.1%}"
          if r['kappa'] != "" and r['exact_accuracy'] != "" and r['low_sensitivity'] != ""
          else f"  {r['condition']}: insufficient data")
print(f"\nTop 5 domains by kappa:")
for r in scored_sorted[:5]:
    print(f"  {r['domain']:<45} κ={r['kappa']} ({r['interpretation']})")
print(f"\nBottom 5 domains by kappa:")
for r in scored_sorted[-5:]:
    print(f"  {r['domain']:<45} κ={r['kappa']} ({r['interpretation']})")
print(f"\nOutput files written:")
for fname in ["concordance_summary.csv","kappa_by_domain.csv",
              "kappa_by_condition.csv","confusion_matrix.csv",
              "patient_level_concordance.csv"]:
    n_rows = sum(1 for _ in csv.DictReader(open(fname, encoding="utf-8")))
    print(f"  {fname} ({n_rows} rows)")

