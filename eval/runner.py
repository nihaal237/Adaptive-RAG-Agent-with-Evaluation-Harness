import json, time
from agent.graph import run_agent
from eval.testset import TEST_CASES
from eval.judges import run_all_judges
from config import RESULTS_PATH

def string_check(answer: str, must_contain: list) -> bool:
    if not must_contain:
        return True
    low = answer.lower()
    return any(s.lower() in low for s in must_contain)

def run_eval():
    results = []
    for case in TEST_CASES:
        start = time.time()
        try:
            result = run_agent(case["query"])
        except Exception as e:
            results.append({"case_id": case["id"], "error": str(e)})
            continue
        latency = time.time() - start

        judges = run_all_judges(case, result)
        keyword_pass = string_check(result["answer"], case["gold_answer_contains"])

        results.append({
            "case_id": case["id"],
            "category": case["category"],
            "difficulty": case["difficulty"],
            "query": case["query"],
            "gold_route": case["gold_route"],
            "actual_route": result["route"],
            "retries": result["retries"],
            "used_fallback": result["used_fallback"],
            "answer": result["answer"],
            "trace": result["trace"],
            "latency_sec": round(latency, 2),
            "keyword_pass": keyword_pass,
            "judges": judges,
        })
        print(f"{case['id']}: route={result['route']} "
+              f"routing={judges['routing'].get('score')} "
+              f"faithfulness={judges['faithfulness'].get('score')} "
+              f"completeness={judges['completeness'].get('score')}")

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {len(results)} results to {RESULTS_PATH}")
    return results

if __name__ == "__main__":
    run_eval()