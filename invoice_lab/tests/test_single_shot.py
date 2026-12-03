"""Chế độ một lần gọi, thử với client giả (không cần Ollama)."""
import json

import pytest

from invoice_lab.agent import BackendUnavailable
from invoice_lab.env.generator import ALL_CODES
from invoice_lab.env.tools import InvoiceEnv
from invoice_lab.env.verifier import verify
from invoice_lab.single_shot import SYSTEM_PROMPT, format_data, lookup_all, run_single_shot


class FixedClient:
    """Trả lời bằng content = hàm(task) -> str."""

    def __init__(self, answer):
        self.answer, self.env, self.calls = answer, None, []

    def chat(self, messages, tools, seed=None, fmt=None):
        self.calls.append({"messages": list(messages), "tools": tools, "fmt": fmt})
        return {"role": "assistant", "content": self.answer(self.env.task)}


def run(answer, seed):
    env = InvoiceEnv()
    client = FixedClient(answer)
    client.env = env
    traj = run_single_shot(env, client, seed)
    return env, client, traj, verify(env.task, traj, env.max_steps)


def truth_json(task):
    return json.dumps({"errors": [{"code": c, "line": l} for c, l in sorted(task.truth, key=str)]})


def test_correct_answer_passes_with_one_model_call():
    for seed in range(30):
        env, client, traj, v = run(truth_json, seed)
        assert v.passed, (seed, v)
        assert len(client.calls) == 1 and client.calls[0]["tools"] == []
        assert client.calls[0]["fmt"]["required"] == ["errors"]
        assert [c["tool"] for c in traj["calls"]][-1] == "submit_findings"


def test_wrong_or_broken_answers_fail():
    seed = next(s for s in range(100) if InvoiceEnv().reset(s) and _has_errors(s))
    assert run(lambda t: '{"errors": []}', seed)[3].reason == "wrong_findings"
    assert run(lambda t: "không phải json", seed)[3].reason == "no_submit"
    assert run(lambda t: '{"errors": [{"code": "vat", "line": null}]}', seed)[3].reason == "invalid_format"


def _has_errors(seed):
    env = InvoiceEnv()
    env.reset(seed)
    return bool(env.task.truth)


def test_prompt_has_raw_data_only_no_answer_leak():
    """Mã lỗi chỉ xuất hiện trong system prompt (định nghĩa chung), không ở phần dữ liệu của từng hóa đơn;
    phần dữ liệu giống nhau dù hóa đơn có lỗi hay không, nên không có dấu hiệu đánh dấu."""
    for seed in range(100):
        env = InvoiceEnv()
        env.reset(seed)
        data = format_data(lookup_all(env))
        # "VAT <thuế suất>%" là nhãn trường có trên mọi hóa đơn, không phải mã lỗi
        stripped = data.replace(f"VAT {env.task.invoice['vat_rate']}%", "")
        assert not any(c in stripped for c in ALL_CODES)
        assert not any(w in data.lower() for w in ("lỗi", "sai", "khác", "error"))
    assert all(c in SYSTEM_PROMPT for c in ALL_CODES)


def test_backend_unavailable_propagates():
    class Down:
        def chat(self, *a, **k):
            raise BackendUnavailable("down")
    with pytest.raises(BackendUnavailable):
        run_single_shot(InvoiceEnv(), Down(), 1)


def test_shot_example_is_clean_and_outside_run_seeds():
    from invoice_lab.single_shot import EXAMPLE_SEED_START, examples
    ex = examples()
    assert [m["role"] for m in ex] == ["user", "assistant"]
    assert json.loads(ex[1]["content"]) == {"errors": []}
    assert EXAMPLE_SEED_START > 100_000  # run_rollouts dùng seed từ 1000, vài trăm task


def test_shots_go_before_task_and_correct_answer_still_passes():
    env = InvoiceEnv()
    client = FixedClient(truth_json)
    client.env = env
    traj = run_single_shot(env, client, 7, shots=True)
    msgs = client.calls[0]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert verify(env.task, traj, env.max_steps).passed
