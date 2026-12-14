"""
Retrieval evaluation for the Financial RAG system.

Goal: metrics you can defend. Every number traces back to chunks in YOUR index.

Three subcommands (run from any folder):

  python retrieval_eval.py find "70,645"            # search the index for a string
  python retrieval_eval.py verify                   # background-check the rag_test_set
  python retrieval_eval.py run                      # verify, then score retrieval

How relevance is defined
  A golden question lists `evidence` = groups of strings. A chunk is relevant if
  it comes from the question's source file AND, for at least one group, ALL
  strings of that group appear in the chunk (case-insensitive, whitespace
  collapsed). Because the whole index is scanned, we know exactly how many
  relevant chunks exist (R) -> NDCG is properly normalised (always <= 1).

What is measured
  Hit@k   : was at least one relevant chunk in the top k?   (evidence recall)
  MRR     : 1 / rank of the first relevant chunk
  P@k     : share of the top k that are relevant
  NDCG@K  : ranking quality, binary relevance, ideal ranking from true R
  Two modes: "filtered" (search only the source doc) and "unfiltered"
  (search the whole index, as a real user would). Unfiltered also reports the
  share of retrieved chunks that came from the wrong document.

What is NOT measured: answer correctness or faithfulness (needs the LLM).
"""

import argparse
import hashlib
import json
import math
import random
import re
import sys
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

GOLDEN_PATH = SCRIPT_DIR / "golden_set.json"
REPORT_PATH = SCRIPT_DIR / "eval_report.json"
WEAK_THRESHOLD = 30        # warn if evidence matches more chunks than this
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42


# ----------------------------------------------------------------------------
# Pure helpers (no heavy imports - unit-testable)
# ----------------------------------------------------------------------------
def normalize(text):
    return re.sub(r"\s+", " ", text or "").strip().lower()


def compile_evidence(raw):
    """Validate + normalise evidence: list of non-empty groups of non-empty strings."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("evidence must be a non-empty list of groups")
    groups = []
    for g in raw:
        if not isinstance(g, list) or not g:
            raise ValueError("each evidence group must be a non-empty list of strings")
        norm = [normalize(s) for s in g]
        if any(not s for s in norm):
            raise ValueError("evidence strings must not be empty")
        groups.append(norm)
    return groups


def matches(norm_text, groups):
    return any(all(s in norm_text for s in g) for g in groups)


def first_snippet(raw_text, groups, width=90):
    collapsed = re.sub(r"\s+", " ", raw_text or "").strip()
    low = collapsed.lower()
    for g in groups:
        if all(s in low for s in g):
            i = low.find(g[0])
            a, b = max(0, i - width), min(len(collapsed), i + len(g[0]) + width)
            return ("..." if a else "") + collapsed[a:b] + ("..." if b < len(collapsed) else "")
    return collapsed[:2 * width]


def compute_metrics(rel, R, K):
    """rel: list[bool] of retrieved chunks in rank order. R: true number of relevant chunks."""
    rel = list(rel)[:K]
    out = {}
    for k in sorted({1, 3, 5, K}):
        out[f"hit@{k}"] = 1.0 if any(rel[:k]) else 0.0
    first = next((i + 1 for i, f in enumerate(rel) if f), None)
    out["mrr"] = 1.0 / first if first else 0.0
    for k in sorted({5, K}):
        out[f"p@{k}"] = sum(rel[:k]) / k
    dcg = sum(1.0 / math.log2(i + 2) for i, f in enumerate(rel) if f)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(R, K)))
    out[f"ndcg@{K}"] = dcg / idcg if idcg > 0 else 0.0
    return out, first


def bootstrap_ci(values, n=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choice(values) for _ in values) / len(values) for _ in range(n)
    )
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


# ----------------------------------------------------------------------------
# Runtime (lazy imports so the pure helpers can be tested without the stack)
# ----------------------------------------------------------------------------
def load_runtime():
    import warnings
    warnings.filterwarnings("ignore")
    from src.ingestion.embedder import load_chroma_index
    from src.retrieval.retriever import retrieve_candidates
    return load_chroma_index(), retrieve_candidates


def load_universe(vs):
    """Every chunk in the index, grouped by source file."""
    data = vs.get(include=["documents", "metadatas"])
    uni = {}
    for text, meta in zip(data.get("documents") or [], data.get("metadatas") or []):
        meta = meta or {}
        src = meta.get("source")
        if not src or not text:
            continue
        uni.setdefault(src, []).append(
            {"raw": text, "norm": normalize(text), "section": meta.get("section", "unknown")}
        )
    return uni


# ----------------------------------------------------------------------------
# find
# ----------------------------------------------------------------------------
def cmd_find(args, vs):
    uni = load_universe(vs)
    needle = normalize(args.text)
    groups = [[needle]]
    print(f'\nSearching the index for "{args.text}" ...\n')
    found_any = False
    for src in sorted(uni):
        if args.source and args.source.lower() not in src.lower():
            continue
        hits = [c for c in uni[src] if needle in c["norm"]]
        if not hits:
            continue
        found_any = True
        print(f"{src}: {len(hits)} chunk(s) of {len(uni[src])}")
        for c in hits[:args.show]:
            print(f"   [{c['section']}] {first_snippet(c['raw'], groups)}")
        print()
    if not found_any:
        print("No chunk contains that string. Check spacing/punctuation, e.g. '$70,645' vs '70,645'.")


# ----------------------------------------------------------------------------
# verify
# ----------------------------------------------------------------------------
def load_golden(path):
    raw_bytes = Path(path).read_bytes()
    data = json.loads(raw_bytes.decode("utf-8"))
    questions = data["questions"] if isinstance(data, dict) else data
    return questions, hashlib.sha256(raw_bytes).hexdigest()


def verify_golden(questions, uni):
    """Background check. Returns list of dicts with status OK / WEAK / INVALID."""
    results, seen_ids = [], set()
    for i, q in enumerate(questions, 1):
        qid = q.get("id") or f"q{i}"
        entry = {"id": qid, "question": q.get("question", ""), "source": q.get("source", ""),
                 "status": "INVALID", "reason": "", "R": 0, "groups": None, "snippets": []}
        try:
            if qid in seen_ids:
                raise ValueError("duplicate id")
            seen_ids.add(qid)
            if not entry["question"].strip():
                raise ValueError("empty question")
            if entry["source"] not in uni:
                raise ValueError(f"source '{entry['source']}' is not in the index")
            groups = compile_evidence(q.get("evidence"))
        except ValueError as e:
            entry["reason"] = str(e)
            results.append(entry)
            continue
        hits = [c for c in uni[entry["source"]] if matches(c["norm"], groups)]
        entry["R"], entry["groups"] = len(hits), groups
        entry["snippets"] = [f"[{c['section']}] {first_snippet(c['raw'], groups)}" for c in hits[:2]]
        if not hits:
            entry["reason"] = "evidence not found in any chunk of that source"
        elif len(hits) > WEAK_THRESHOLD:
            entry["status"], entry["reason"] = "WEAK", f"evidence matches {len(hits)} chunks - not very specific"
        else:
            entry["status"] = "OK"
        results.append(entry)
    return results


def print_verification(results):
    print("\n" + "=" * 78)
    print("rag test set BACKGROUND CHECK")
    print("=" * 78)
    for r in results:
        print(f"\n[{r['status']}] {r['id']}  (relevant chunks in index: {r['R']})")
        print(f"   Q: {r['question']}")
        print(f"   Source: {r['source']}")
        if r["reason"]:
            print(f"   Note: {r['reason']}")
        for s in r["snippets"]:
            print(f"   Evidence: {s}")
    ok = sum(r["status"] == "OK" for r in results)
    weak = sum(r["status"] == "WEAK" for r in results)
    bad = sum(r["status"] == "INVALID" for r in results)
    print("\n" + "-" * 78)
    print(f"OK: {ok}   WEAK (kept, review): {weak}   INVALID (excluded): {bad}")
    print("Read each 'Evidence' line: it must actually answer the question.")
    print("=" * 78)


# ----------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------
def evaluate(valid, vs, retrieve, K):
    per_q = []
    for r in valid:
        q_entry = {"id": r["id"], "question": r["question"], "source": r["source"], "R": r["R"], "modes": {}}
        for mode in ("filtered", "unfiltered"):
            docs = retrieve(r["question"], vs, top_k=K,
                            source_filter=r["source"] if mode == "filtered" else None)
            rel, retrieved = [], []
            for d in docs:
                src = (d.metadata or {}).get("source")
                is_rel = src == r["source"] and matches(normalize(d.page_content), r["groups"])
                rel.append(is_rel)
                retrieved.append({"source": src, "section": (d.metadata or {}).get("section", "unknown"),
                                  "relevant": is_rel, "snippet": re.sub(r"\s+", " ", d.page_content)[:160]})
            metrics, first = compute_metrics(rel, r["R"], K)
            if mode == "unfiltered":
                wrong = sum(1 for x in retrieved if x["source"] != r["source"])
                metrics["wrong_doc_rate"] = wrong / len(retrieved) if retrieved else 0.0
            q_entry["modes"][mode] = {"metrics": metrics, "first_hit_rank": first,
                                      "n_retrieved": len(docs), "retrieved": retrieved}
        per_q.append(q_entry)
    return per_q


def summarise(per_q):
    summary = {}
    for mode in ("filtered", "unfiltered"):
        names = list(per_q[0]["modes"][mode]["metrics"].keys())
        summary[mode] = {}
        for name in names:
            vals = [q["modes"][mode]["metrics"][name] for q in per_q]
            lo, hi = bootstrap_ci(vals)
            summary[mode][name] = {"mean": sum(vals) / len(vals), "ci_low": lo, "ci_high": hi}
    return summary


def print_results(per_q, summary, K):
    print("\n" + "=" * 78)
    print(f"PER-QUESTION RESULTS (top-{K})")
    print("=" * 78)
    print(f"{'id':<22}{'R':>5}  {'1st hit (filtered)':>20}  {'1st hit (unfiltered)':>22}")
    for q in per_q:
        f = q["modes"]["filtered"]["first_hit_rank"]
        u = q["modes"]["unfiltered"]["first_hit_rank"]
        print(f"{q['id']:<22}{q['R']:>5}  {str(f or 'MISS'):>20}  {str(u or 'MISS'):>22}")

    print("\n" + "=" * 78)
    print(f"SUMMARY  (n = {len(per_q)} verified questions; mean [95% bootstrap CI])")
    print("=" * 78)
    names = list(summary["filtered"].keys())
    print(f"{'metric':<16}{'filtered':>26}{'unfiltered':>26}")
    for n in names:
        def cell(mode):
            s = summary[mode].get(n)
            return f"{s['mean']:.3f} [{s['ci_low']:.2f}-{s['ci_high']:.2f}]" if s else "-"
        print(f"{n:<16}{cell('filtered'):>26}{cell('unfiltered'):>26}")

    misses = [(q, m) for q in per_q for m in ("filtered", "unfiltered")
              if q["modes"][m]["first_hit_rank"] is None]
    if misses:
        print("\n" + "-" * 78)
        print("MISSES (no relevant chunk in top-K) - top 3 retrieved, for diagnosis")
        print("-" * 78)
        for q, m in misses:
            print(f"\n{q['id']} [{m}]  Q: {q['question']}")
            for x in q["modes"][m]["retrieved"][:3]:
                print(f"   - {x['source']} [{x['section']}] {x['snippet'][:100]}")
    if len(per_q) < 30:
        print(f"\nNote: n={len(per_q)} is small, so the intervals are wide. Aim for 30+ verified questions.")


def log_mlflow(summary, meta):
    try:
        import mlflow
        mlflow.set_tracking_uri((PROJECT_ROOT / "mlruns").as_uri())
        mlflow.set_experiment("financial-rag-retrieval-eval")
        with mlflow.start_run(run_name=f"retrieval_eval_{datetime.now():%Y%m%d_%H%M}"):
            mlflow.log_params({k: v for k, v in meta.items() if isinstance(v, (str, int, float))})
            for mode, ms in summary.items():
                for name, s in ms.items():
                    mlflow.log_metric(f"{mode}_{name}".replace("@", "_at_"), s["mean"])
        print("Logged to MLflow (experiment: financial-rag-retrieval-eval).")
    except Exception as e:
        print(f"MLflow logging skipped: {e}")


def cmd_run(args, vs, retrieve):
    questions, golden_hash = load_golden(args.golden)
    uni = load_universe(vs)
    results = verify_golden(questions, uni)
    print_verification(results)
    valid = [r for r in results if r["status"] in ("OK", "WEAK")]
    excluded = [r["id"] for r in results if r["status"] == "INVALID"]
    if not valid:
        print("\nNo valid questions to score. Fix the rag_test_set first.")
        return 1
    per_q = evaluate(valid, vs, retrieve, args.k)
    summary = summarise(per_q)
    print_results(per_q, summary, args.k)

    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "k": args.k,
        "rag_test_set_sha256": golden_hash,
        "questions_total": len(questions),
        "questions_scored": len(valid),
        "questions_excluded": ",".join(excluded),
        "index_total_chunks": sum(len(v) for v in uni.values()),
        "index_chunks_per_source": {s: len(uni[s]) for s in sorted({r["source"] for r in valid})},
    }
    Path(args.report).write_text(
        json.dumps({"meta": meta, "summary": summary, "per_question": per_q}, indent=2), encoding="utf-8")
    print(f"\nFull audit trail saved to: {args.report}")
    if not args.no_mlflow:
        log_mlflow(summary, {k: v for k, v in meta.items() if k != "index_chunks_per_source"})
    return 0


# ----------------------------------------------------------------------------
# entry
# ----------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description="Auditable retrieval evaluation")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find", help="search the index for a string")
    f.add_argument("text")
    f.add_argument("--source", help="only sources whose name contains this")
    f.add_argument("--show", type=int, default=2, help="snippets per source")
    for name in ("verify", "run"):
        s = sub.add_parser(name)
        s.add_argument("--golden", default=str(GOLDEN_PATH))
        if name == "run":
            s.add_argument("--k", type=int, default=10)
            s.add_argument("--report", default=str(REPORT_PATH))
            s.add_argument("--no-mlflow", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "run" and args.k < 5:
        print("--k must be at least 5")
        return 2
    vs, retrieve = load_runtime()
    if args.cmd == "find":
        cmd_find(args, vs)
        return 0
    if args.cmd == "verify":
        questions, _ = load_golden(args.golden)
        print_verification(verify_golden(questions, load_universe(vs)))
        return 0
    return cmd_run(args, vs, retrieve)


if __name__ == "__main__":
    sys.exit(main())