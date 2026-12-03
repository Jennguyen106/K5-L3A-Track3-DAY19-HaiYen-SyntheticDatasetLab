"""Lọc rollouts.jsonl thành dataset và tính stats.json.

    python -m invoice_lab.build_dataset [--in data/rollouts.jsonl]

Mỗi lượt được CHẤM LẠI từ đầu: sinh lại task theo seed (generator tất định) rồi gọi verify().
Nếu kết quả khác verdict đã ghi lúc chạy thì báo ra (stats["reverify_mismatch"]).

Xuất ra data/:
  kept.jsonl      các lượt PASS (messages dùng cho SFT)
  rejected.jsonl  các lượt FAIL kèm reason/detail
  pairs.jsonl     cặp chosen/rejected cùng seed (DPO)
  stats.json      mọi con số dùng trong README
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .env.generator import Difficulty, generate
from .env.tools import MAX_STEPS
from .env.verifier import verify

DATA = Path(__file__).resolve().parent / "data"


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def difficulty_of(rec: dict) -> Difficulty:
    d = dict(rec.get("config", {}).get("difficulty") or {})
    if "p_errors" in d:
        d["p_errors"] = tuple(d["p_errors"])
    return Difficulty(**d)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def sample(rec: dict, v) -> dict:
    t = rec["trajectory"]
    return {"seed": rec["seed"], "rollout": rec["rollout"], "model": rec["config"].get("model"),
            "truth": rec["truth"], "passed": v.passed, "reason": v.reason, "detail": v.detail,
            "n_calls": len(t.get("calls", [])), "messages": t.get("messages", [])}


def build(records: list[dict], out_dir: Path) -> dict:
    kept, rejected, mismatch = [], [], []
    by_seed: dict[int, dict[str, list]] = defaultdict(lambda: {"pass": [], "fail": []})
    reasons, fail_by_code, total_by_code = Counter(), Counter(), Counter()
    seed_has_errors = {}
    latencies = []

    for rec in records:
        task = generate(rec["seed"], difficulty_of(rec))
        v = verify(task, rec["trajectory"], MAX_STEPS)
        if v.passed != rec["verdict"]["passed"] or v.reason != rec["verdict"]["reason"]:
            mismatch.append({"seed": rec["seed"], "rollout": rec["rollout"],
                             "stored": rec["verdict"]["reason"], "recomputed": v.reason})
        s = sample(rec, v)
        (kept if v.passed else rejected).append(s)
        by_seed[rec["seed"]]["pass" if v.passed else "fail"].append(s)
        reasons[v.reason] += 1
        seed_has_errors[rec["seed"]] = bool(task.truth)
        codes = {c for c, _ in task.truth} or {"CLEAN"}
        for c in codes:
            total_by_code[c] += 1
            if not v.passed:
                fail_by_code[c] += 1
        if rec["trajectory"].get("latency_s") is not None:
            latencies.append(rec["trajectory"]["latency_s"])

    pairs = []
    for seed, g in sorted(by_seed.items()):
        for chosen, rej in zip(g["pass"], g["fail"]):
            pairs.append({"seed": seed, "chosen": chosen["messages"], "rejected": rej["messages"],
                          "rejected_reason": rej["reason"]})

    n = len(records)
    n_pass = len(kept)
    per_seed_rate = {s: len(g["pass"]) / (len(g["pass"]) + len(g["fail"])) for s, g in by_seed.items()}
    stats = {
        "models": sorted({r["config"].get("model") for r in records}),
        "rollouts": n,
        "tasks": len(by_seed),
        "pass": n_pass,
        "fail": n - n_pass,
        "pass_rate": round(n_pass / n, 4) if n else None,
        "tasks_all_pass": sum(1 for r in per_seed_rate.values() if r == 1),
        "tasks_all_fail": sum(1 for r in per_seed_rate.values() if r == 0),
        "tasks_mixed": sum(1 for r in per_seed_rate.values() if 0 < r < 1),
        "clean_tasks": sum(1 for e in seed_has_errors.values() if not e),
        "dpo_pairs": len(pairs),
        "fail_reasons": dict(reasons.most_common()),
        "fail_rate_by_code": {c: {"rollouts": total_by_code[c], "fail": fail_by_code[c],
                                  "fail_rate": round(fail_by_code[c] / total_by_code[c], 4)}
                              for c in sorted(total_by_code)},
        "latency_s_mean": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "reverify_mismatch": mismatch,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "kept.jsonl", kept)
    write_jsonl(out_dir / "rejected.jsonl", rejected)
    write_jsonl(out_dir / "pairs.jsonl", pairs)
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, default=DATA / "rollouts.jsonl")
    ap.add_argument("--out", type=Path, default=DATA)
    a = ap.parse_args()
    stats = build(load(a.inp), a.out)
    print(json.dumps({k: v for k, v in stats.items() if k != "fail_rate_by_code"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
