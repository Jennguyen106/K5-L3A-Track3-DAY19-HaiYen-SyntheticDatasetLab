"""Vòng lặp agent, thử với client giả (không cần Ollama)."""
import json

from invoice_lab.agent import MAX_NUDGES, extract_tool_calls, run_episode
from invoice_lab.env.tools import InvoiceEnv
from invoice_lab.env.verifier import verify


class ScriptedClient:
    """Trả lần lượt các message định sẵn; message là hàm(task) -> dict."""

    def __init__(self, script):
        self.script, self.i = script, 0

    def chat(self, messages, tools, seed=None):
        msg = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        return msg(self.env.task) if callable(msg) else msg


def call(name, args, as_string=False):
    return {"function": {"name": name, "arguments": json.dumps(args) if as_string else args}}


def full_audit_script(errors):
    return [
        lambda t: {"role": "assistant", "content": "", "tool_calls": [
            call("get_invoice", {"invoice_id": t.invoice_id}),
            call("get_po", {"po_number": t.invoice["po_number"]}),
        ]},
        lambda t: {"role": "assistant", "content": "", "tool_calls": [
            call("get_receipt", {"po_number": t.invoice["po_number"]}, as_string=True),
            call("get_vendor", {"tax_code": t.invoice["vendor_tax_code"]}),
            call("get_paid_invoices", {"tax_code": t.invoice["vendor_tax_code"]}),
        ]},
        lambda t: {"role": "assistant", "content": "", "tool_calls": [
            call("submit_findings", {"errors": errors(t)})]},
    ]


def run(script, seed=11):
    env, client = InvoiceEnv(), ScriptedClient(script)
    client.env = env
    traj = run_episode(env, client, seed)
    return env, traj, verify(env.task, traj)


def test_correct_scripted_agent_passes():
    truth = lambda t: [{"code": c, "line": l} for c, l in t.truth]
    env, traj, v = run(full_audit_script(truth))
    assert v.passed, v
    assert traj["end_reason"] == "submitted"
    assert [m["role"] for m in traj["messages"][:2]] == ["system", "user"]
    assert sum(m["role"] == "tool" for m in traj["messages"]) == 6


def test_text_only_model_is_nudged_then_stopped():
    env, traj, v = run([{"role": "assistant", "content": "Hóa đơn có vẻ ổn."}])
    assert traj["nudges"] == MAX_NUDGES and traj["end_reason"] == "no_tool_call"
    assert v.reason == "no_submit"


def test_client_exception_is_recorded_and_fails():
    class Boom:
        def chat(self, *a, **k):
            raise TimeoutError("model too slow")
    env = InvoiceEnv()
    traj = run_episode(env, Boom(), 3)
    assert traj["error"].startswith("TimeoutError")
    assert verify(env.task, traj).reason == "exception"


def test_tool_call_printed_as_json_in_content_is_parsed():
    msg = {"content": 'Tôi sẽ gọi: {"name": "get_invoice", "arguments": {"invoice_id": "INV-000001"}}'}
    assert extract_tool_calls(msg) == [("get_invoice", {"invoice_id": "INV-000001"})]
    assert extract_tool_calls({"content": "không có json"}) == []


def test_unreachable_backend_raises_instead_of_recording_failure():
    import pytest
    from invoice_lab.agent import BackendUnavailable, OllamaClient
    client = OllamaClient("qwen3:4b", host="http://127.0.0.1:9", timeout=2)
    with pytest.raises(BackendUnavailable):
        run_episode(InvoiceEnv(), client, 1)
    with pytest.raises(BackendUnavailable):
        client.check()


def test_nudge_lists_missing_lookups_without_leaking_answer():
    from invoice_lab.agent import LOOKUP_TOOLS, nudge
    from invoice_lab.env.generator import ALL_CODES
    for seed in range(50):
        env = InvoiceEnv()
        env.reset(seed)
        first = nudge(env)
        assert all(t in first for t in LOOKUP_TOOLS)
        env.step("get_invoice", {"invoice_id": env.task.invoice_id})
        second = nudge(env)
        assert "get_invoice" not in second and "get_po" in second
        inv = env.task.invoice
        for text in (first, second):
            assert not any(c in text for c in ALL_CODES)
            assert inv["po_number"] not in text and inv["vendor_tax_code"] not in text
