"""Compare rules, Qwen embeddings and hybrid retrieval on the same 23 queries."""
import argparse
from statistics import mean
import sys
import time

from _actions import ACTION_SPECS
from _benchmark import CAPTIONS, MANIFEST, ROOT, options, read_json, write_json


ACTION_QUERIES = [
    {"id": "ACT_" + spec["key"], "text": spec["instruction"], "kind": "action",
     "match_keywords": spec["match_keywords"], "avoid_keywords": spec["avoid_keywords"]}
    for spec in ACTION_SPECS
]
GENRE_ALIASES = {
    "Hiphop": {"LA-style Hip-Hop", "Middle Hip-Hop", "Hip-Hop"},
    "Popping": {"Popping"},
    "Locking": {"Locking"},
    "Street Jazz": {"Street Jazz", "Ballet Jazz", "Jazz"},
    "Breaking": {"Breaking"},
    "House": {"House"},
    "Waacking": {"Waacking"},
}


def build_queries(manifest: dict) -> list[dict]:
    queries = []
    for c in manifest["cases"]:
        for cond in ("C1", "C2"):
            if cond not in c["prompts"]:
                continue
            p = c["prompts"][cond]
            queries.append({
                "id": f"{c['id']}_{cond}",
                "text": p["text"],
                "kind": "genre" if p.get("genre") else "texture",
                "target_genre": p.get("genre"),
                "match_keywords": (),
                "avoid_keywords": (),
            })
    queries.extend(ACTION_QUERIES)
    return queries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--top-k", type=int, default=10)
    modes = ("rules", "embedding", "hybrid")
    parser.add_argument("--backends", nargs="+", choices=modes, default=modes)
    args = parser.parse_args()
    if args.top_k < 1 or len(set(args.backends)) != len(args.backends):
        parser.error("Choose a positive --top-k and distinct retrieval backends.")
    out = args.run_dir / "results" / "retriever_ablation.json"
    if out.exists():
        parser.error(f"{out} exists. Use a fresh run directory.")
    if not CAPTIONS.is_file():
        parser.error(f"Missing {CAPTIONS}. Build the AtomicDance library first.")
    sys.path.insert(0, str(ROOT))
    from dance_agent.motion_retrieval.retriever import MotionRetriever

    queries = build_queries(read_json(MANIFEST))
    summary = {"n_queries": len(queries), "top_k": args.top_k, "backends": {}}
    for backend in args.backends:
        print(f"Evaluating {backend}", flush=True)
        ret = MotionRetriever(samples_path=CAPTIONS, backend=backend, device=args.device)
        per_query = []
        genre_precisions = []
        action_precisions = []
        no_leg_clean_rates = []
        latencies_ms = []
        zero_hits = 0

        for q in queries:
            t0 = time.perf_counter()
            matches = ret.search(q["text"], top_k=args.top_k)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            n_hits = len(matches)
            if n_hits == 0:
                zero_hits += 1

            genre_prec = None
            if q["kind"] == "genre" and q.get("target_genre"):
                allowed = GENRE_ALIASES.get(q["target_genre"], {q["target_genre"]})
                if n_hits:
                    ok = sum(
                        1
                        for m in matches
                        if m.sample.get("source_genre") in allowed
                    )
                    genre_prec = ok / n_hits
                else:
                    genre_prec = 0.0
                genre_precisions.append(genre_prec)

            action_prec = None
            avoid_clean = None
            if q["kind"] == "action":
                if n_hits:
                    ok = 0
                    clean = 0
                    for m in matches:
                        s = m.sample
                        txt = str(s.get("caption", "")) + " " + " ".join(s.get("action_tags", []))
                        has_target = any(k in txt for k in q["match_keywords"])
                        has_avoid = bool(q["avoid_keywords"]) and any(k in txt for k in q["avoid_keywords"])
                        if has_target and not has_avoid:
                            ok += 1
                        if not has_avoid:
                            clean += 1
                    action_prec = ok / n_hits
                    if q["avoid_keywords"]:
                        avoid_clean = clean / n_hits
                else:
                    action_prec = 0.0
                    if q["avoid_keywords"]:
                        avoid_clean = 0.0
                action_precisions.append(action_prec)
                if avoid_clean is not None:
                    no_leg_clean_rates.append(avoid_clean)

            per_query.append({
                "id": q["id"],
                "kind": q["kind"],
                "text": q["text"],
                "hits": n_hits,
                "top_score": round(float(matches[0].score), 4) if matches else None,
                "genre_prec": round(genre_prec, 3) if genre_prec is not None else None,
                "action_prec": round(action_prec, 3) if action_prec is not None else None,
                "avoid_clean_rate": round(avoid_clean, 3) if avoid_clean is not None else None,
                "latency_ms": round(dt_ms, 2),
            })

        summary["backends"][backend] = {
            "query_coverage": round((len(queries) - zero_hits) / len(queries), 4),
            "fallback_rate": round(zero_hits / len(queries), 4),
            "zero_hit_count": zero_hits,
            "genre_precision_at_k": round(mean(genre_precisions), 4) if genre_precisions else None,
            "action_precision_at_k": round(mean(action_precisions), 4) if action_precisions else None,
            "no_leg_clean_rate_at_k": round(mean(no_leg_clean_rates), 4) if no_leg_clean_rates else None,
            "mean_latency_ms": round(mean(latencies_ms), 2) if latencies_ms else None,
            "per_query": per_query,
        }
        stats = summary["backends"][backend]
        print(f"Coverage {stats['query_coverage']:.1%}   Genre {stats['genre_precision_at_k']:.1%}   "
              f"Action {stats['action_precision_at_k']:.1%}")
        del ret
    write_json(out, summary)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
