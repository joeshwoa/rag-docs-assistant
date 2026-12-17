"""Retrieval + answer evaluation against a running API.

Uploads sample_docs/ into a project, indexes it, then for each question in eval_questions.json reports:
  hit@k  - the expected file is in the top-k passages
  MRR    - mean reciprocal rank of the first passage from the expected file that contains the expected text
  answer - (with --answers) the expected text appears in the generated answer, and a cited source is the expected file

Usage:
  python scripts/evaluate.py --url http://localhost:8080 --api-key YOUR_KEY --project 1 --k 3 --answers
"""

import argparse
import json
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--project", type=int, default=1)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--answers", action="store_true", help="also call the answer endpoint (uses LLM tokens)")
    ap.add_argument("--skip-ingest", action="store_true")
    args = ap.parse_args()

    client = httpx.Client(base_url=args.url, timeout=180, headers={"X-API-Key": args.api_key} if args.api_key else {})
    print("health:", client.get("/api/v1/health").json())
    p = args.project

    if not args.skip_ingest:
        files = [("files", (f.name, f.read_bytes())) for f in sorted((ROOT / "sample_docs").iterdir()) if f.is_file()]
        for r in client.post(f"/api/v1/data/upload/{p}", files=files).raise_for_status().json():
            print(f"  upload {r['filename']:<26} {r['signal']}")
        job = client.post(f"/api/v1/data/process-and-push/{p}", json={}).raise_for_status().json()
        while job["status"] in ("PENDING", "STARTED"):
            time.sleep(1)
            job = client.get(f"/api/v1/tasks/{job['task_execution_id']}").raise_for_status().json()
        print("  indexing:", job["status"], json.dumps(job.get("result"), ensure_ascii=False)[:200])

    questions = json.loads((ROOT / "scripts" / "eval_questions.json").read_text(encoding="utf-8"))
    hits_at_k, rr_sum, answer_ok = 0, 0.0, 0
    for q in questions:
        hits = client.post(f"/api/v1/nlp/index/search/{p}", json={"text": q["question"], "limit": args.k}).raise_for_status().json()
        files = [h["filename"] for h in hits]
        hit = q["expected_file"] in files
        rank = next((i + 1 for i, h in enumerate(hits) if h["filename"] == q["expected_file"] and q["expected_text"] in h["text"]), None)
        hits_at_k += hit
        rr_sum += 1 / rank if rank else 0
        line = f"[{'HIT ' if hit else 'MISS'}] rank={rank or '-'}  {q['question']}"
        if args.answers:
            a = client.post(f"/api/v1/nlp/index/answer/{p}", json={"text": q["question"]}).raise_for_status().json()
            cited = {s["filename"] for s in a["sources"] if s["cited"]}
            ok = q["expected_text"] in a["answer"] and q["expected_file"] in cited
            answer_ok += ok
            line += f"\n        answer[{'OK' if ok else 'CHECK'}] ({a['mode']}, {a['latency_ms']} ms, ${a['cost_usd']}): {a['answer'][:160]!r}"
        print(line)

    n = len(questions)
    print(f"\nhit@{args.k}: {hits_at_k}/{n} = {hits_at_k / n:.2f}   MRR@{args.k}: {rr_sum / n:.3f}" +
          (f"   answers correct and cited: {answer_ok}/{n}" if args.answers else ""))


if __name__ == "__main__":
    main()
