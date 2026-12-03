"""Chạy N task × k lượt với model qua Ollama, chấm bằng verifier, ghi từng lượt ra JSONL.

Pilot:     python -m invoice_lab.run_rollouts --model qwen3:4b --no-think --pilot
Chạy chính: python -m invoice_lab.run_rollouts --model qwen3:4b --no-think --tasks 40 --k 4
Một lần gọi (model nhỏ, CPU): python -m invoice_lab.run_rollouts --model qwen2.5:1.5b --mode single --tasks 5 --k 1

Mỗi dòng output = một lượt: seed, rollout, cấu hình, trajectory, verdict.
Chạy lại cùng lệnh sẽ bỏ qua các (seed, rollout) đã có trong file (resume).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from .agent import BackendUnavailable, OllamaClient, run_episode
from .env.tools import InvoiceEnv
from .single_shot import run_single_shot
from .env.verifier import verify

DATA = Path(__file__).resolve().parent / "data"


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            keys.add((r["seed"], r["rollout"]))
    return keys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--num-predict", type=int, default=512, help="số token tối đa model được sinh mỗi lần gọi")
    ap.add_argument("--no-think", action="store_true", help="tắt chế độ suy nghĩ (qwen3)")
    ap.add_argument("--start", type=int, default=1000, help="seed đầu tiên")
    ap.add_argument("--tasks", type=int, default=40)
    ap.add_argument("--k", type=int, default=4, help="số lượt mỗi task")
    ap.add_argument("--mode", choices=["tools", "single"], default="tools",
                    help="tools: model tự gọi tool nhiều bước; single: harness tra cứu, model trả JSON một lần")
    ap.add_argument("--shots", action="store_true", help="(mode single) thêm 1 ví dụ hóa đơn sạch")
    ap.add_argument("--pilot", action="store_true", help="10 task × 2 lượt, ghi vào pilot.jsonl")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    if a.pilot:
        a.tasks, a.k = 10, 2
    out = a.out or DATA / ("pilot.jsonl" if a.pilot else "rollouts.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    client = OllamaClient(a.model, a.host, a.temperature, think=False if a.no_think else None,
                          num_predict=a.num_predict)
    try:
        client.check()
    except BackendUnavailable as e:
        sys.exit(f"Lỗi: {e}")
    env = InvoiceEnv()
    run = (lambda e, c, s, chat_seed: run_single_shot(e, c, s, chat_seed, shots=a.shots)) \n        if a.mode == "single" else run_episode
    skip = done_keys(out)
    stats, t0 = Counter(), time.perf_counter()
    todo = [(s, r) for s in range(a.start, a.start + a.tasks) for r in range(a.k) if (s, r) not in skip]
    print(f"{len(todo)} lượt cần chạy ({len(skip)} đã có) → {out}")

    with out.open("a", encoding="utf-8") as f:
        for i, (seed, r) in enumerate(todo, 1):
            try:
                traj = run(env, client, seed, chat_seed=seed * 100 + r)
            except BackendUnavailable as e:  # lỗi hạ tầng: dừng, không ghi; chạy lại sẽ resume
                sys.exit(f"Dừng ở seed={seed} r={r}: {e}")
            v = verify(env.task, traj, env.max_steps)
            rec = {"seed": seed, "rollout": r, "config": {**client.config(), "mode": a.mode, "shots": a.shots},
                   "truth": sorted([c, l] for c, l in env.task.truth),
                   "verdict": v.to_dict(), "trajectory": traj}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            stats[v.reason] += 1
            el = time.perf_counter() - t0
            print(f"[{i}/{len(todo)}] seed={seed} r={r} {'PASS' if v.passed else 'FAIL'} "
                  f"{v.reason:24s} {traj['latency_s']:6.1f}s  pass={stats['ok']}/{i}  "
                  f"ETA {el / i * (len(todo) - i) / 60:.0f} phút", flush=True)

    n = sum(stats.values())
    if n:
        print(f"\nXong {n} lượt: PASS {stats['ok']}/{n} = {stats['ok'] / n:.0%}. Lý do: {dict(stats.most_common())}")


if __name__ == "__main__":
    main()
