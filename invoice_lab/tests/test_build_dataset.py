"""build_dataset: chấm lại đúng, lọc kept/rejected, ghép cặp, đếm stats."""
import json

from invoice_lab.build_dataset import build
from invoice_lab.env.reference import audit
from invoice_lab.env.tools import InvoiceEnv
from invoice_lab.env.verifier import verify


def make_record(seed, rollout, good: bool, tamper_verdict=False):
    env = InvoiceEnv()
    env.reset(seed)
    if good:
        audit(env)
    else:  # nộp [] mà không tra cứu gì → FAIL incomplete_audit
        env.step("submit_findings", {"errors": []})
    traj = env.trajectory()
    traj.update(error=None, messages=[{"role": "user", "content": f"s{seed}r{rollout}"}], latency_s=1.0)
    v = verify(env.task, traj, env.max_steps)
    verdict = v.to_dict()
    if tamper_verdict:
        verdict = {"passed": not v.passed, "reason": "tampered", "detail": {}}
    return {"seed": seed, "rollout": rollout, "config": {"model": "fake"},
            "truth": sorted([c, l] for c, l in env.task.truth), "verdict": verdict, "trajectory": traj}


def test_build_counts_and_pairs(tmp_path):
    recs = [make_record(1, 0, True), make_record(1, 1, False),
            make_record(2, 0, True), make_record(2, 1, True),
            make_record(3, 0, False)]
    stats = build(recs, tmp_path)
    assert (stats["rollouts"], stats["pass"], stats["fail"]) == (5, 3, 2)
    assert (stats["tasks_all_pass"], stats["tasks_mixed"], stats["tasks_all_fail"]) == (1, 1, 1)
    assert stats["dpo_pairs"] == 1
    assert stats["fail_reasons"] == {"ok": 3, "incomplete_audit": 2}
    assert stats["reverify_mismatch"] == []

    kept = [json.loads(l) for l in (tmp_path / "kept.jsonl").read_text(encoding="utf-8").splitlines()]
    rej = [json.loads(l) for l in (tmp_path / "rejected.jsonl").read_text(encoding="utf-8").splitlines()]
    pairs = [json.loads(l) for l in (tmp_path / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(k["passed"] for k in kept) and not any(r["passed"] for r in rej)
    assert pairs[0]["seed"] == 1 and pairs[0]["rejected_reason"] == "incomplete_audit"
    assert json.loads((tmp_path / "stats.json").read_text(encoding="utf-8")) == stats


def test_rechecks_stored_verdict(tmp_path):
    """Verdict ghi trong file bị sửa tay → build chấm lại theo verifier và báo lệch."""
    stats = build([make_record(5, 0, True, tamper_verdict=True)], tmp_path)
    assert stats["pass"] == 1
    assert stats["reverify_mismatch"] == [{"seed": 5, "rollout": 0, "stored": "tampered", "recomputed": "ok"}]
