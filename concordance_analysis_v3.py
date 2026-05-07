"""
Concordance Analysis v3 — reads extracted_scores_v3_[COND].csv
Identical logic to v2; outputs v3 files.
Also produces a direct v2 vs v3 comparison for GI sub-domains.
"""
import csv, os
from collections import defaultdict
csv.field_size_limit(10**7)

BAND_ORDER = {"Low":0,"Med-low":1,"Med-high":2,"High":3}
BAND_LABELS = ["Low","Med-low","Med-high","High"]

RESP_DOMAINS = {
    "resp_coughing_band","resp_wheezing_band","resp_chest_tightness_band",
    "resp_exercise_tolerance_band","resp_shortness_breath_band",
    "resp_night_symptoms_band","resp_treatment_problems_band","resp_total_band",
}

DOMAIN_COLS = [
    "pedsql_physical_band","pedsql_emotional_band","pedsql_social_band",
    "pedsql_school_band","pedsql_psychosocial_band","pedsql_total_band",
    "gi_stomach_pain_band","gi_stomach_discomfort_band","gi_food_drink_limits_band",
    "gi_trouble_swallowing_band","gi_choking_gagging_band","gi_heartburn_band",
    "gi_nausea_vomiting_band","gi_gas_bloating_band","gi_constipation_band",
    "gi_bowel_movements_band","gi_blood_stool_band","gi_total_band",
    "armqol_bowel_symptoms_band","armqol_urinary_symptoms_band",
    "armqol_social_functioning_band","armqol_emotional_functioning_band",
    "armqol_body_image_band","armqol_total_band",
]

GI_DOMAINS = [
    "gi_stomach_pain_band","gi_stomach_discomfort_band","gi_food_drink_limits_band",
    "gi_trouble_swallowing_band","gi_choking_gagging_band","gi_heartburn_band",
    "gi_nausea_vomiting_band","gi_gas_bloating_band","gi_constipation_band",
    "gi_bowel_movements_band","gi_blood_stool_band","gi_total_band",
]

FILEB_SCORE_TO_BAND_COL = {
    "pedsql_physical":"pedsql_physical_band","pedsql_emotional":"pedsql_emotional_band",
    "pedsql_social":"pedsql_social_band","pedsql_school":"pedsql_school_band",
    "pedsql_psychosocial":"pedsql_psychosocial_band","pedsql_total":"pedsql_total_band",
    "gi_stomach_pain":"gi_stomach_pain_band","gi_stomach_discomfort":"gi_stomach_discomfort_band",
    "gi_food_drink_limits":"gi_food_drink_limits_band","gi_trouble_swallowing":"gi_trouble_swallowing_band",
    "gi_choking_gagging":"gi_choking_gagging_band","gi_heartburn":"gi_heartburn_band",
    "gi_nausea_vomiting":"gi_nausea_vomiting_band","gi_gas_bloating":"gi_gas_bloating_band",
    "gi_constipation":"gi_constipation_band","gi_bowel_movements":"gi_bowel_movements_band",
    "gi_blood_stool":"gi_blood_stool_band","gi_total":"gi_total_band",
    "armqol_bowel_symptoms":"armqol_bowel_symptoms_band","armqol_urinary_symptoms":"armqol_urinary_symptoms_band",
    "armqol_social_functioning":"armqol_social_functioning_band",
    "armqol_emotional_functioning":"armqol_emotional_functioning_band",
    "armqol_body_image":"armqol_body_image_band","armqol_total":"armqol_total_band",
}

def score_to_band(s):
    if s in ("N/A","",None): return "N/A"
    try:
        v=float(s)
        if v<=50: return "Low"
        if v<=65: return "Med-low"
        if v<=80: return "Med-high"
        return "High"
    except: return "N/A"

def weighted_kappa(pairs):
    n=len(pairs)
    if n<2: return None,n,None,None
    k=4
    W=[[1-abs(i-j)/(k-1) for j in range(k)] for i in range(k)]
    O=[[0]*k for _ in range(k)]; rm=[0]*k; cm=[0]*k
    for t,p in pairs:
        i,j=BAND_ORDER[t],BAND_ORDER[p]; O[i][j]+=1; rm[i]+=1; cm[j]+=1
    po=sum(W[i][j]*O[i][j] for i in range(k) for j in range(k))/n
    pe=sum(W[i][j]*rm[i]*cm[j] for i in range(k) for j in range(k))/(n*n)
    kappa=round((po-pe)/(1-pe),4) if pe<1 else 1.0
    return kappa,n,round(po,4),round(pe,4)

def interp(k):
    if k is None: return "insufficient data"
    if k<0: return "poor"
    if k<0.20: return "slight"
    if k<0.40: return "fair"
    if k<0.60: return "moderate"
    if k<0.80: return "substantial"
    return "almost perfect"

conditions=["EA","ARM","CDH","HD"]
domain_pairs=defaultdict(list)
condition_pairs=defaultdict(list)
low_sensitivity=defaultdict(list)
patient_records=[]

print("Loading and merging File B and File C (v3)...\n")
for cond in conditions:
    fileb_path=f"{cond}_FileB_groundtruth.csv"
    filec_path=f"extracted_scores_v3_{cond}.csv"
    if not os.path.exists(fileb_path) or not os.path.exists(filec_path):
        print(f"  WARNING: missing files for {cond}")
        continue
    fileb={r["id"]:r for r in csv.DictReader(open(fileb_path,encoding="utf-8"))}
    filec={r["patient_id"]:r for r in csv.DictReader(open(filec_path,encoding="utf-8"))}
    matched=0
    for pid,b in fileb.items():
        c=filec.get(pid)
        if not c: continue
        matched+=1
        for sc,bc in FILEB_SCORE_TO_BAND_COL.items():
            if bc in RESP_DOMAINS: continue
            tb=score_to_band(b.get(sc,"N/A"))
            pb=c.get(bc,"N/A")
            if tb=="N/A" or pb=="N/A" or pb=="EXTRACTION_FAILED" or pb not in BAND_ORDER: continue
            pair=(tb,pb)
            domain_pairs[bc].append(pair)
            condition_pairs[cond].append((tb,pb,bc))
            if tb=="Low": low_sensitivity[bc].append(pair)
            patient_records.append({
                "patient_id":pid,"condition":cond,"age_band":b.get("age_band",""),
                "domain":bc,"true_band":tb,"pred_band":pb,
                "exact_match":int(tb==pb),
                "adjacent":int(abs(BAND_ORDER[tb]-BAND_ORDER[pb])<=1),
                "error_direction":"correct" if tb==pb else "over" if BAND_ORDER[pb]>BAND_ORDER[tb] else "under",
            })
    print(f"  {cond}: {matched} patients matched")

# kappa by domain
domain_results=[]
for bc in DOMAIN_COLS:
    pairs=domain_pairs.get(bc,[])
    k,n,po,pe=weighted_kappa(pairs)
    exact=sum(1 for t,p in pairs if t==p)/n if n>0 else None
    lp=low_sensitivity.get(bc,[])
    ls=sum(1 for t,p in lp if p=="Low")/len(lp) if lp else None
    domain_results.append({
        "domain":bc,"n_pairs":n,
        "kappa":k if k is not None else "",
        "interpretation":interp(k),
        "exact_accuracy":round(exact,4) if exact is not None else "",
        "low_n":len(lp),
        "low_sensitivity":round(ls,4) if ls is not None else "",
    })

# kappa by condition
condition_results=[]
for cond in conditions:
    pa=[(t,p) for t,p,d in condition_pairs.get(cond,[])]
    k,n,po,pe=weighted_kappa(pa)
    exact=sum(1 for t,p in pa if t==p)/n if n>0 else None
    lp=[(t,p) for t,p in pa if t=="Low"]
    ls=sum(1 for t,p in lp if p=="Low")/len(lp) if lp else None
    condition_results.append({
        "condition":cond,"n_pairs":n,
        "kappa":k if k is not None else "",
        "interpretation":interp(k),
        "exact_accuracy":round(exact,4) if exact is not None else "",
        "low_n":len(lp),
        "low_sensitivity":round(ls,4) if ls is not None else "",
    })

# overall
all_pairs=[(t,p) for t,p,d in [i for sl in condition_pairs.values() for i in sl]]
ok,on,opo,ope=weighted_kappa(all_pairs)
oe=sum(1 for t,p in all_pairs if t==p)/on if on>0 else None
ol=[(t,p) for t,p in all_pairs if t=="Low"]
ols=sum(1 for t,p in ol if p=="Low")/len(ol) if ol else None

# confusion matrix
conf_counts=defaultdict(int)
for t,p in all_pairs: conf_counts[(t,p)]+=1
conf_rows=[]
for tb in BAND_LABELS:
    rt=sum(conf_counts[(tb,p)] for p in BAND_LABELS)
    for pb in BAND_LABELS:
        n_=conf_counts[(tb,pb)]
        conf_rows.append({"true_band":tb,"pred_band":pb,"count":n_,
                          "row_pct":round(n_/rt,4) if rt>0 else 0})

# write outputs
for fname,rows,fields in [
    ("kappa_by_domain_v3.csv",
     sorted(domain_results,key=lambda x:float(x["kappa"]) if x["kappa"]!="" else -99),
     ["domain","n_pairs","kappa","interpretation","exact_accuracy","low_n","low_sensitivity"]),
    ("kappa_by_condition_v3.csv",condition_results,
     ["condition","n_pairs","kappa","interpretation","exact_accuracy","low_n","low_sensitivity"]),
    ("confusion_matrix_v3.csv",conf_rows,
     ["true_band","pred_band","count","row_pct"]),
    ("patient_level_concordance_v3.csv",patient_records,
     ["patient_id","condition","age_band","domain","true_band","pred_band",
      "exact_match","adjacent","error_direction"]),
]:
    with open(fname,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

# error direction
over=sum(conf_counts[(t,p)] for t in BAND_LABELS for p in BAND_LABELS
         if BAND_LABELS.index(p)>BAND_LABELS.index(t))
under=sum(conf_counts[(t,p)] for t in BAND_LABELS for p in BAND_LABELS
          if BAND_LABELS.index(p)<BAND_LABELS.index(t))
exact_n=sum(conf_counts[(t,t)] for t in BAND_LABELS)
adj=sum(conf_counts[(t,p)] for t in BAND_LABELS for p in BAND_LABELS
        if abs(BAND_LABELS.index(t)-BAND_LABELS.index(p))==1)

scored=[r for r in domain_results if r["kappa"]!=""]
scored_s=sorted(scored,key=lambda x:float(x["kappa"]),reverse=True)

print(f"\n{'='*60}")
print(f"CONCORDANCE ANALYSIS v3 — SUMMARY")
print(f"{'='*60}")
print(f"Total paired observations:    {on:,}")
print(f"Overall weighted kappa:       {ok} ({interp(ok)})")
print(f"Overall exact accuracy:       {oe:.1%}" if oe else "")
print(f"Low-band sensitivity:         {ols:.1%}" if ols else "")
print(f"Adjacent match rate:          {adj/on:.1%}" if on>0 else "")
print(f"Far error rate (≥2 bands):    {(on-exact_n-adj)/on:.1%}" if on>0 else "")
print(f"Error direction:              over={over/(over+under):.1%}  under={under/(over+under):.1%}"
      if (over+under)>0 else "")
print(f"\nDomain kappa distribution:")
print(f"  Almost perfect (≥0.80):     {sum(1 for r in scored if float(r['kappa'])>=0.80)}")
print(f"  Substantial  (0.60–0.79):   {sum(1 for r in scored if 0.60<=float(r['kappa'])<0.80)}")
print(f"  Moderate     (0.40–0.59):   {sum(1 for r in scored if 0.40<=float(r['kappa'])<0.60)}")
print(f"  Fair/poor    (< 0.40):      {sum(1 for r in scored if float(r['kappa'])<0.40)}")
print(f"\nBy condition:")
for r in condition_results:
    if r['kappa']!="" and r['exact_accuracy']!="" and r['low_sensitivity']!="":
        print(f"  {r['condition']:<6} κ={r['kappa']}  ({r['interpretation']})  "
              f"acc={float(r['exact_accuracy']):.1%}  low-sens={float(r['low_sensitivity']):.1%}")
print(f"\nTop 5 domains:")
for r in scored_s[:5]:
    print(f"  {r['domain']:<45} κ={r['kappa']} ({r['interpretation']})")
print(f"\nBottom 5 domains:")
for r in scored_s[-5:]:
    print(f"  {r['domain']:<45} κ={r['kappa']} ({r['interpretation']})")
print(f"\nPer-band precision and recall:")
print(f"  {'Band':<12} {'Recall':>8} {'Precision':>10} {'n_true':>8} {'n_pred':>8}")
for b in BAND_LABELS:
    nt=sum(conf_counts[(b,p)] for p in BAND_LABELS)
    np_=sum(conf_counts[(t,b)] for t in BAND_LABELS)
    tp=conf_counts[(b,b)]
    rec=tp/nt if nt>0 else 0
    prec=tp/np_ if np_>0 else 0
    print(f"  {b:<12} {rec:>8.1%} {prec:>10.1%} {nt:>8} {np_:>8}")

# v2 vs v3 GI comparison
print(f"\n{'='*60}")
print(f"GI SUB-DOMAIN COMPARISON: v2 vs v3")
print(f"{'='*60}")
v2_file = "kappa_by_domain_v2.csv"
if os.path.exists(v2_file):
    v2 = {r["domain"]:r for r in csv.DictReader(open(v2_file,encoding="utf-8"))}
    v3 = {r["domain"]:r for r in zip(domain_results,domain_results) and
          {r["domain"]:r for r in domain_results}}
    v3 = {r["domain"]:r for r in domain_results}
    print(f"\n{'Domain':<40} {'v2 κ':>8} {'v3 κ':>8} {'Δκ':>8}")
    print("-"*60)
    for bc in GI_DOMAINS:
        v2r = v2.get(bc,{})
        v3r = v3.get(bc,{})
        v2k = float(v2r.get("kappa",0)) if v2r.get("kappa","")!="" else None
        v3k = float(v3r.get("kappa",0)) if v3r.get("kappa","")!="" else None
        delta = f"{v3k-v2k:+.4f}" if v2k is not None and v3k is not None else "N/A"
        arrow = "↑" if v3k and v2k and v3k>v2k else ("↓" if v3k and v2k and v3k<v2k else "=")
        print(f"  {bc:<38} {v2k if v2k else 'N/A':>8} {v3k if v3k else 'N/A':>8} {delta:>8} {arrow}")

print(f"\nOutput files: kappa_by_domain_v3.csv, kappa_by_condition_v3.csv,")
print(f"  confusion_matrix_v3.csv, patient_level_concordance_v3.csv")

