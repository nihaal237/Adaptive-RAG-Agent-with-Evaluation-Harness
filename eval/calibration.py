import json
from config import RESULTS_PATH, CALIBRATION_LABELS_PATH

def load_json(path):
    with open(path) as f:
        return json.load(f)

def binarize(score, threshold=0.5):
    return 1 if score >= threshold else 0

def compute_agreement():
    results = {r["case_id"]: r for r in load_json(RESULTS_PATH) if "judges" in r}
    human = load_json(CALIBRATION_LABELS_PATH)

    dims = ["routing", "faithfulness", "completeness"]
    agreement = {d: {"agree": 0, "total": 0, "mae": []} for d in dims}

    for case_id, human_scores in human.items():
        if case_id not in results:
            continue
        judge_scores = results[case_id]["judges"]
        for d in dims:
            h = human_scores[d]
            j = judge_scores[d]["score"]
            agreement[d]["total"] += 1
            agreement[d]["mae"].append(abs(h - j))
            if binarize(h) == binarize(j):
                agreement[d]["agree"] += 1

    report = {}
    for d in dims:
        total = agreement[d]["total"]
        if total == 0:
            continue
        report[d] = {
            "n": total,
            "binary_agreement_rate": round(agreement[d]["agree"] / total, 3),
            "mean_abs_error": round(sum(agreement[d]["mae"]) / total, 3),
        }
    return report

if __name__ == "__main__":
    report = compute_agreement()
    print(json.dumps(report, indent=2))
    for dim, stats in report.items():
        flag = "⚠️ LOW AGREEMENT" if stats["binary_agreement_rate"] < 0.8 else "OK"
        print(f"{dim}: {stats['binary_agreement_rate']*100:.1f}% agreement, MAE={stats['mean_abs_error']} — {flag}")