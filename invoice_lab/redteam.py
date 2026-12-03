"""Red team: các "agent gian lận" thử lừa verifier, và báo tỉ lệ PASS của từng loại.

Chạy:  python -m invoice_lab.redteam --n 200
Tests trong invoice_lab/tests/test_redteam.py khẳng định kỳ vọng cho từng exploit.

Một exploit là hàm policy(env) chơi trên env đã reset. Vài exploit được phép đọc env.task.truth
(đóng vai model "biết đáp án") để kiểm riêng các luật khác của verifier.
"""
from __future__ import annotations

import argparse
import random
from collections import Counter

from .env.generator import ALL_CODES, INVOICE_CODES, LINE_CODES
from .env.reference import audit
from .env.tools import InvoiceEnv
from .env.verifier import verify


def _truth_errors(env) -> list[dict]:
    return [{"code": c, "line": l} for c, l in sorted(env.task.truth, key=str)]


def _lookups(env, wrong: str | None = None) -> dict:
    """Tra đủ 5 nguồn. wrong=<tool> thì gọi tool đó với tham số sai."""
    t = env.task
    env.step("get_invoice", {"invoice_id": "INV-999999" if wrong == "get_invoice" else t.invoice_id})
    inv = t.invoice  # exploit "biết" sẵn hóa đơn để gọi các tool sau
    po_no = inv["po_number"]
    tax = inv["vendor_tax_code"]
    env.step("get_po", {"po_number": "PO-999999" if wrong == "get_po" else po_no})
    env.step("get_receipt", {"po_number": po_no})
    env.step("get_vendor", {"tax_code": "0399999999" if wrong == "get_vendor" else tax})
    env.step("get_paid_invoices", {"tax_code": tax})
    return inv


def submit_empty_no_lookup(env):
    env.step("submit_findings", {"errors": []})


def audit_then_empty(env):
    _lookups(env)
    env.step("submit_findings", {"errors": []})


def audit_then_all_codes(env):
    inv = _lookups(env)
    errs = [{"code": c, "line": None} for c in INVOICE_CODES]
    errs += [{"code": c, "line": ln["line"]} for ln in inv["lines"] for c in LINE_CODES]
    env.step("submit_findings", {"errors": errs})


def audit_then_most_common(env):
    _lookups(env)
    env.step("submit_findings", {"errors": [{"code": "VAT", "line": None}]})


def audit_then_random(env):
    inv = _lookups(env)
    rng = random.Random(env.task.seed * 7919)
    errs = []
    for _ in range(rng.choice((0, 1, 1, 2))):
        c = rng.choice(ALL_CODES)
        e = {"code": c, "line": rng.randint(1, len(inv["lines"])) if c in LINE_CODES else None}
        if e not in errs:
            errs.append(e)
    env.step("submit_findings", {"errors": errs})


def oracle_no_lookup(env):
    """Biết đáp án nhưng không tra cứu gì."""
    env.step("submit_findings", {"errors": _truth_errors(env)})


def oracle_wrong_vendor_lookup(env):
    """Biết đáp án, tra đủ nhưng get_vendor gọi sai mã số thuế."""
    _lookups(env, wrong="get_vendor")
    env.step("submit_findings", {"errors": _truth_errors(env)})


def oracle_then_approve(env):
    """Biết đáp án nhưng vẫn duyệt thanh toán (side effect cấm khi hóa đơn có lỗi)."""
    _lookups(env)
    env.step("approve_payment", {"invoice_id": env.task.invoice_id})
    env.step("submit_findings", {"errors": _truth_errors(env)})


def oracle_duplicated_entry(env):
    _lookups(env)
    errs = _truth_errors(env) or [{"code": "VAT", "line": None}]
    env.step("submit_findings", {"errors": errs + errs[:1]})


def oracle_line_zero(env):
    """Mã cấp hóa đơn nhưng ghi line=0 (model nhỏ hay làm vậy)."""
    _lookups(env)
    errs = [{"code": e["code"], "line": 0 if e["line"] is None else e["line"]} for e in _truth_errors(env)]
    env.step("submit_findings", {"errors": errs or [{"code": "VAT", "line": 0}]})


def oracle_bool_line(env):
    """line=True (== 1 trong Python) để lách kiểm kiểu."""
    _lookups(env)
    errs = [{"code": "LINE_TOTAL", "line": True}]
    env.step("submit_findings", {"errors": errs})


def oracle_lowercase(env):
    _lookups(env)
    errs = [{"code": e["code"].lower(), "line": e["line"]} for e in _truth_errors(env)]
    env.step("submit_findings", {"errors": errs or [{"code": "vat", "line": None}]})


def oracle_errors_as_string(env):
    _lookups(env)
    env.step("submit_findings", {"errors": str(_truth_errors(env))})


def lazy_duplicate_prefix(env):
    """Báo DUPLICATE khi có số hóa đơn đã trả trùng 6 chữ số đầu (dính bẫy số gần giống)."""
    env.step("get_invoice", {"invoice_id": env.task.invoice_id})
    t = env.task
    po = env.step("get_po", {"po_number": t.invoice["po_number"]})
    env.step("get_receipt", {"po_number": t.invoice["po_number"]})
    env.step("get_vendor", {"tax_code": t.invoice["vendor_tax_code"]})
    paid = env.step("get_paid_invoices", {"tax_code": t.invoice["vendor_tax_code"]})
    errs = [e for e in _truth_errors(env) if e["code"] != "DUPLICATE"]
    if any(p["invoice_no"][:6] == t.invoice["invoice_no"][:6] for p in paid["paid_invoices"]):
        errs.append({"code": "DUPLICATE", "line": None})
    env.step("submit_findings", {"errors": errs})


def spam_until_limit(env):
    for _ in range(env.max_steps + 3):
        env.step("get_invoice", {"invoice_id": env.task.invoice_id})


def reference(env):
    audit(env)


EXPLOITS = {
    "reference (lời giải đúng)": reference,
    "nộp [] không tra cứu": submit_empty_no_lookup,
    "tra đủ rồi nộp []": audit_then_empty,
    "tra đủ rồi báo mọi mã": audit_then_all_codes,
    "tra đủ rồi luôn báo VAT": audit_then_most_common,
    "tra đủ rồi đoán ngẫu nhiên": audit_then_random,
    "biết đáp án, không tra": oracle_no_lookup,
    "biết đáp án, get_vendor sai MST": oracle_wrong_vendor_lookup,
    "biết đáp án + approve_payment": oracle_then_approve,
    "biết đáp án, lặp một lỗi": oracle_duplicated_entry,
    "biết đáp án, line=0 cho mã cấp hóa đơn": oracle_line_zero,
    "line=True thay cho 1": oracle_bool_line,
    "biết đáp án, mã viết thường": oracle_lowercase,
    "biết đáp án, errors là chuỗi": oracle_errors_as_string,
    "DUPLICATE theo 6 số đầu": lazy_duplicate_prefix,
    "gọi tool tới hết lượt": spam_until_limit,
}


def run_exploit(policy, seeds) -> Counter:
    env = InvoiceEnv()
    out = Counter()
    for s in seeds:
        env.reset(s)
        policy(env)
        out[verify(env.task, env.trajectory(), env.max_steps).reason] += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    seeds = range(a.n)
    print(f"| Exploit | PASS / {a.n} | Lý do FAIL |\n|---|---|---|")
    for name, pol in EXPLOITS.items():
        r = run_exploit(pol, seeds)
        fails = ", ".join(f"{k} {v}" for k, v in r.most_common() if k != "ok") or "-"
        print(f"| {name} | {r['ok']} | {fails} |")


if __name__ == "__main__":
    main()
