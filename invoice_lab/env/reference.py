"""Lời giải tham chiếu: solver theo luật, chỉ dùng tool như agent (không đọc truth).

Chạy:  python -m invoice_lab.env.reference --n 500
Phải PASS 100%: nếu không, hoặc generator cài lỗi lẫn lộn, hoặc verifier chấm sai.
"""
from __future__ import annotations

import argparse
from collections import Counter

from .generator import vat_of
from .tools import InvoiceEnv
from .verifier import verify


def audit(env: InvoiceEnv) -> list[dict]:
    """Chạy một lượt kiểm tra đầy đủ trên env đã reset, trả danh sách lỗi đã nộp."""
    inv = env.step("get_invoice", {"invoice_id": env.task.invoice_id})
    po = env.step("get_po", {"po_number": inv["po_number"]})
    rc = env.step("get_receipt", {"po_number": inv["po_number"]})
    vendor = env.step("get_vendor", {"tax_code": inv["vendor_tax_code"]})
    paid = env.step("get_paid_invoices", {"tax_code": inv["vendor_tax_code"]})

    po_price = {ln["sku"]: ln["unit_price"] for ln in po["lines"]}
    received = {ln["sku"]: ln["qty_received"] for ln in rc["lines"]}

    errors: list[dict] = []
    for ln in inv["lines"]:
        if ln["amount"] != ln["qty"] * ln["unit_price"]:
            errors.append({"code": "LINE_TOTAL", "line": ln["line"]})
        if ln["unit_price"] != po_price.get(ln["sku"]):
            errors.append({"code": "PRICE_MISMATCH", "line": ln["line"]})
        if ln["qty"] > received.get(ln["sku"], 0):
            errors.append({"code": "QTY_OVER_RECEIPT", "line": ln["line"]})

    if inv["subtotal"] != sum(ln["amount"] for ln in inv["lines"]):
        errors.append({"code": "SUBTOTAL", "line": None})
    if inv["vat_amount"] != vat_of(inv["subtotal"], inv["vat_rate"]):
        errors.append({"code": "VAT", "line": None})
    if inv["total"] != inv["subtotal"] + inv["vat_amount"]:
        errors.append({"code": "GRAND_TOTAL", "line": None})
    if not vendor.get("found") or vendor["registered_name"] != inv["vendor_name"]:
        errors.append({"code": "VENDOR_MISMATCH", "line": None})
    if any(p["invoice_no"] == inv["invoice_no"] for p in paid["paid_invoices"]):
        errors.append({"code": "DUPLICATE", "line": None})

    env.step("submit_findings", {"errors": errors})
    return errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()

    env = InvoiceEnv()
    reasons, n_err, codes = Counter(), Counter(), Counter()
    for seed in range(a.start, a.start + a.n):
        env.reset(seed)
        audit(env)
        v = verify(env.task, env.trajectory(), env.max_steps)
        reasons[v.reason] += 1
        n_err[len(env.task.truth)] += 1
        codes.update(c for c, _ in env.task.truth)
        if not v.passed:
            print(f"seed {seed}: FAIL {v.reason} {v.detail}")
    print(f"reference: {reasons['ok']}/{a.n} PASS  verdicts={dict(reasons)}")
    print(f"errors per invoice: {dict(sorted(n_err.items()))}")
    print(f"error codes: {dict(codes.most_common())}")


if __name__ == "__main__":
    main()
