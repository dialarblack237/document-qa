"""Evaluate retrieval + abstention on the fictional sample PDFs (offline, deterministic).

Metrics
  hit@1 / hit@3  : the expected (file, page) is among the top-1 / top-3 retrieved chunks
                   (ranking only, independent of the abstain threshold).
  answered       : in-scope questions that were NOT abstained on (threshold applied).
  abstain acc.   : out-of-scope questions for which the system answered "not found".

Run:  python eval/run_eval.py [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from docqa.embedders import HashingTfidfEmbedder
from docqa.generators import ExtractiveGenerator
from docqa.rag import DEFAULT_MIN_SCORE, answer_question, build_index
from docqa.store import Index


def run_eval(samples: Path = ROOT / "samples", questions: Path = ROOT / "eval" / "questions.json",
             min_score: float = DEFAULT_MIN_SCORE, k: int = 3) -> dict:
    data = json.loads(Path(questions).read_text(encoding="utf-8"))
    emb = HashingTfidfEmbedder()
    index: Index = build_index([samples], emb)
    gen = ExtractiveGenerator()
    h1 = h3 = answered = 0
    misses = []
    for item in data["in_scope"]:
        hits = index.search(emb.embed([item["q"]])[0], k)
        pages = [(h.chunk.file, h.chunk.page) for h in hits]
        want = (item["file"], item["page"])
        h1 += bool(pages and pages[0] == want)
        h3 += want in pages
        if want not in pages[:1]:
            misses.append({"q": item["q"], "expected": list(want), "top3": [list(p) for p in pages]})
        ans = answer_question(item["q"], index, gen, emb, k=k, min_score=min_score)
        answered += not ans.abstained
    abstained = sum(
        answer_question(q, index, gen, emb, k=k, min_score=min_score).abstained for q in data["out_of_scope"]
    )
    n_in, n_out = len(data["in_scope"]), len(data["out_of_scope"])
    return {
        "in_scope": n_in, "out_of_scope": n_out, "min_score": min_score,
        "hit_at_1": round(h1 / n_in, 4), "hit_at_3": round(h3 / n_in, 4),
        "in_scope_answered": round(answered / n_in, 4),
        "abstain_accuracy": round(abstained / n_out, 4),
        "counts": {"hit1": h1, "hit3": h3, "answered": answered, "abstained": abstained},
        "top1_misses": misses,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    ap.add_argument("--sweep", action="store_true", help="show the abstain-threshold trade-off")
    args = ap.parse_args(argv)
    if args.sweep:
        print("threshold  in-scope answered  abstention accuracy")
        for t in (0.05, 0.10, 0.15, 0.20, 0.25):
            r = run_eval(min_score=t)
            print(f"{t:<10.2f} {r['in_scope_answered']:<18.1%} {r['abstain_accuracy']:.1%}")
        return 0
    r = run_eval(min_score=args.min_score)
    if args.json:
        print(json.dumps(r, indent=2))
        return 0
    c = r["counts"]
    print(f"Questions: {r['in_scope']} in scope, {r['out_of_scope']} out of scope (threshold {r['min_score']})")
    print(f"hit@1                    {r['hit_at_1']:.1%}  ({c['hit1']}/{r['in_scope']})")
    print(f"hit@3                    {r['hit_at_3']:.1%}  ({c['hit3']}/{r['in_scope']})")
    print(f"in-scope answered        {r['in_scope_answered']:.1%}  ({c['answered']}/{r['in_scope']})")
    print(f"abstention accuracy      {r['abstain_accuracy']:.1%}  ({c['abstained']}/{r['out_of_scope']})")
    for m in r["top1_misses"]:
        print(f"  top-1 miss: {m['q']!r} expected {m['expected']} got {m['top3'][:1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
