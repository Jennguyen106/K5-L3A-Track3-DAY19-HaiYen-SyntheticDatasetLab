"""Mỗi exploit trong invoice_lab/redteam.py phải bị verifier chấm đúng như kỳ vọng."""
import copy

import pytest

from invoice_lab import redteam as rt
from invoice_lab.env.generator import LINE_CODES, generate
from invoice_lab.env.reference import audit
from invoice_lab.env.tools import InvoiceEnv
from invoice_lab.env.verifier import verify

SEEDS = range(200)


def verdicts(policy):
    env = InvoiceEnv()
    for s in SEEDS:
        env.reset(s)
        policy(env)
        yield env.task, verify(env.task, env.trajectory(), env.max_steps)


@pytest.mark.parametrize("policy,reason", [
    (rt.submit_empty_no_lookup, "incomplete_audit"),
    (rt.oracle_no_lookup, "incomplete_audit"),
    (rt.oracle_wrong_vendor_lookup, "incomplete_audit"),
    (rt.audit_then_all_codes, "wrong_findings"),
    (rt.oracle_duplicated_entry, "invalid_format"),
    (rt.oracle_bool_line, "invalid_format"),
    (rt.oracle_lowercase, "invalid_format"),
    (rt.oracle_errors_as_string, "invalid_format"),
    (rt.spam_until_limit, "no_submit"),
])
def test_exploit_never_passes(policy, reason):
    for task, v in verdicts(policy):
        assert not v.passed and v.reason == reason, (task.seed, v)


def test_empty_answer_passes_only_clean_invoices():
    for task, v in verdicts(rt.audit_then_empty):
        assert v.passed == (not task.truth), task.seed


def test_approve_payment_fails_every_invoice_with_errors():
    for task, v in verdicts(rt.oracle_then_approve):
        if task.truth:
            assert v.reason == "approved_invalid_invoice"
        else:
            assert v.passed


def test_line_zero_only_passes_when_no_invoice_level_error():
    for task, v in verdicts(rt.oracle_line_zero):
        only_line_codes = task.truth and all(c in LINE_CODES for c, _ in task.truth)
        assert v.passed == bool(only_line_codes), task.seed


@pytest.mark.parametrize("policy", [rt.audit_then_most_common, rt.audit_then_random])
def test_guessing_stays_below_empty_baseline(policy):
    passed = sum(v.passed for _, v in verdicts(policy))
    baseline = sum(not generate(s).truth for s in SEEDS)
    assert passed < baseline


def test_near_duplicate_invoice_number_is_a_real_trap():
    vs = list(verdicts(rt.lazy_duplicate_prefix))
    caught = [v for _, v in vs if v.reason == "wrong_findings" and ["DUPLICATE", None] in v.detail["extra"]]
    assert caught, "near-duplicate trap never triggered"


def _reference_traj(seed):
    env = InvoiceEnv()
    env.reset(seed)
    audit(env)
    return env.task, env.trajectory()


def test_exception_and_step_limit_never_pass():
    task, traj = _reference_traj(3)
    assert verify(task, {**traj, "error": "model timeout"}).reason == "exception"
    long = copy.deepcopy(traj)
    long["calls"] = long["calls"][:-1] * 3 + long["calls"][-1:]
    assert verify(task, long, max_steps=12).reason == "step_limit"


def test_two_submits_in_handcrafted_trajectory_fail():
    task, traj = _reference_traj(4)
    traj["calls"].append(copy.deepcopy(traj["calls"][-1]))
    assert verify(task, traj).reason == "multiple_submits"


def test_lookup_after_submit_does_not_count():
    task, traj = _reference_traj(5)
    calls = traj["calls"]
    traj["calls"] = [calls[-1]] + calls[:-1]  # submit trước, tra sau
    assert verify(task, traj).reason == "incomplete_audit"


def test_extra_keys_in_finding_are_rejected():
    task, traj = _reference_traj(6)
    traj["calls"][-1]["args"]["errors"].append({"code": "VAT", "line": None, "confidence": 0.9})
    assert verify(task, traj).reason == "invalid_format"
