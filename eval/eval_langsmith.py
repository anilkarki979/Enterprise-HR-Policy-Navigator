import json
import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple


# Add project root to PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from rag import answer_question

# Optional: send pass/fail feedback to LangSmith if API key is configured
def _langsmith_client():
    try:
        from langsmith import Client
        api_key = os.getenv("LANGCHAIN_API_KEY")
        if not api_key:
            return None
        return Client()
    except Exception:
        return None

def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items

def _contains_all(text: str, keywords: List[str]) -> Tuple[bool, List[str]]:
    t = (text or "").lower()
    missing = [k for k in keywords if k.lower() not in t]
    return (len(missing) == 0, missing)

def _has_expected_source(answer_text: str, expected_sources: List[str]) -> Tuple[bool, List[str]]:
    # We expect the model output contains a "Sources:" block that includes filenames
    t = (answer_text or "")
    missing = [s for s in expected_sources if s not in t]
    return (len(missing) == 0, missing)

def _is_not_found(answer_text: str) -> bool:
    return "Not found in provided documents." in (answer_text or "")

def _submit_feedback(client, run_id: str, key: str, score: int, comment: str):
    # Feedback shows up in LangSmith under the run
    try:
        client.create_feedback(run_id=run_id, key=key, score=score, comment=comment)
    except Exception as e:
        # Don't fail the evaluation if feedback cannot be sent
        print(f"   (LangSmith feedback skipped: {e})")

def main():
    qpath = Path(__file__).parent / "eval_questions.jsonl"
    tests = _load_jsonl(str(qpath))

    client = _langsmith_client()

    total = len(tests)
    passed = 0

    print(f"Running {total} evaluation tests...")
    print("LangSmith feedback:", "ENABLED" if client else "DISABLED (set LANGCHAIN_API_KEY to enable)")
    print("-" * 80)

    for t in tests:
        tid = t["id"]
        question = t["question"]
        expected_sources = t.get("expected_sources", [])
        must_include = t.get("must_include", [])
        not_found_expected = bool(t.get("not_found_expected", False))

        print(f"[{tid}] Q: {question}")

        result = answer_question(question, k=4)
        ans = result.get("answer", "")
        run_id = result.get("run_id")

        checks = []
        # Check 1: Not-found behavior
        if not_found_expected:
            ok_nf = _is_not_found(ans)
            checks.append(("not_found", ok_nf, "Expected Not found response"))
        else:
            ok_nf = not _is_not_found(ans)
            checks.append(("not_found", ok_nf, "Should NOT be Not found"))

        # Check 2: Expected sources appear in output
        ok_src, missing_src = _has_expected_source(ans, expected_sources) if expected_sources else (True, [])
        checks.append(("sources", ok_src, f"Missing sources: {missing_src}" if missing_src else "Sources OK"))

        # Check 3: Must-include keywords appear
        ok_kw, missing_kw = _contains_all(ans, must_include) if must_include else (True, [])
        checks.append(("keywords", ok_kw, f"Missing keywords: {missing_kw}" if missing_kw else "Keywords OK"))

        test_pass = all(c[1] for c in checks)

        if test_pass:
            passed += 1
            status = "PASS ✅"
        else:
            status = "FAIL ❌"

        print(f"   Result: {status}")
        for name, ok, msg in checks:
            print(f"   - {name}: {'OK' if ok else 'FAIL'} | {msg}")

        # Optional: send evaluation feedback to LangSmith run
        if client and run_id:
            score = 1 if test_pass else 0
            comment = "; ".join([f"{n}={'OK' if ok else 'FAIL'}" for n, ok, _ in checks])
            _submit_feedback(client, run_id, key="eval_pass", score=score, comment=comment)

        print("-" * 80)

    print(f"Final Score: {passed}/{total} passed ({(passed/total)*100:.1f}%)")

    if client:
        print("Open LangSmith → Project runs to view traces + eval_pass feedback per run.")
    else:
        print("Tip: Set LANGCHAIN_API_KEY + LANGCHAIN_TRACING_V2=true to enable LangSmith traces/feedback.")

if __name__ == "__main__":
    main()
