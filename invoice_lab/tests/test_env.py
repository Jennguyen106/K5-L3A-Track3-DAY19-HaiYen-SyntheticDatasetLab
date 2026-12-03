import json

import pytest

from invoice_lab.env.generator import ALL_CODES, generate
from invoice_lab.env.reference import audit
from invoice_lab.env.tools import InvoiceEnv
from invoice_lab.env.verifier import verify

SEEDS = range(500)


def test_same_seed_same_task():
    a, b = generate(42), generate(42)
    assert a.invoice == b.invoice and a.po == b.po and a.truth == b.truth


def test_reference_passes_every_seed():
    env = InvoiceEnv()
    for s in SEEDS:
        env.reset(s)
        audit(env)
        v = verify(env.task, env.trajectory(), env.max_steps)
        assert v.passed, (s, v)


def test_error_mix_has_clean_and_dirty_invoices():
    n = [len(generate(s).truth) for s in SEEDS]
    assert 0.2 < n.count(0) / len(n) < 0.4
    assert max(n) == 2
    codes = {c for s in SEEDS for c, _ in generate(s).truth}
    assert codes == set(ALL_CODES)


def test_verdict_survives_json_roundtrip():
    """Dataset lưu dạng JSON: chấm lại từ file phải ra cùng kết quả."""
    env = InvoiceEnv()
    for s in range(100):
        env.reset(s)
        audit(env)
        traj = json.loads(json.dumps(env.trajectory(), ensure_ascii=False))
        assert verify(env.task, traj).passed


def test_tool_outputs_do_not_leak_answer():
    env = InvoiceEnv()
    for s in SEEDS:
        env.reset(s)
        audit(env)
        blob = json.dumps([c["result"] for c in env.trajectory()["calls"][:-1]], ensure_ascii=False)
        assert not any(code in blob for code in ALL_CODES), s


def test_agent_cannot_tamper_with_task_through_results():
    env = InvoiceEnv()
    env.reset(1)
    inv = env.step("get_invoice", {"invoice_id": env.task.invoice_id})
    inv["total"] = 0
    inv["lines"].clear()
    assert env.task.invoice["total"] != 0 and env.task.invoice["lines"]


@pytest.mark.parametrize("name,args", [
    ("delete_everything", {}),
    ("get_invoice", "INV-000001"),
    ("get_invoice", {}),
    ("get_po", {"po_number": 123}),
    ("submit_findings", {}),
])
def test_bad_tool_calls_return_error_not_crash(name, args):
    env = InvoiceEnv()
    env.reset(1)
    assert "error" in env.step(name, args)
    assert not env.done


def test_episode_stops_after_submit_and_after_step_limit():
    env = InvoiceEnv()
    env.reset(2)
    env.step("submit_findings", {"errors": []})
    assert env.done and env.step("get_invoice", {"invoice_id": "x"}) == {"error": "episode_finished"}
    env.reset(2)
    for _ in range(env.max_steps):
        env.step("get_invoice", {"invoice_id": env.task.invoice_id})
    assert env.done and env.end_reason == "max_steps"
