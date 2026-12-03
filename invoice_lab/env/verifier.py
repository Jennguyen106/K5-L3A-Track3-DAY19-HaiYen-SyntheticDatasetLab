"""Verifier: chấm một trajectory, trả PASS/FAIL kèm lý do.

Thứ tự kiểm (dừng ở lỗi đầu tiên):
  1. exception      - lượt chạy bị lỗi ngoài env (agent crash, model lỗi) → FAIL
  2. step_limit     - quá số lần gọi tool
  3. approved_invalid_invoice - gọi approve_payment khi hóa đơn có lỗi (side effect cấm)
  4. no_submit / multiple_submits
  5. invalid_format - submit sai schema, mã lạ, line sai, trùng lặp
  6. incomplete_audit - chưa tra đủ 5 nguồn (hóa đơn, PO, phiếu nhập, NCC, lịch sử) với đúng tham số,
                        trước khi submit. Chặn kiểu đoán mò hoặc luôn nộp [] mà vẫn trúng.
  7. wrong_findings - tập lỗi báo khác tập lỗi đã cài (ghi missing / extra)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .generator import ALL_CODES, LINE_CODES, Task


@dataclass
class Verdict:
    passed: bool
    reason: str
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def required_lookups(task: Task) -> dict[str, tuple[str, str]]:
    """tool -> (tên tham số, giá trị đúng) mà một lượt kiểm tra đầy đủ phải gọi."""
    inv = task.invoice
    return {
        "get_invoice": ("invoice_id", task.invoice_id),
        "get_po": ("po_number", inv["po_number"]),
        "get_receipt": ("po_number", inv["po_number"]),
        "get_vendor": ("tax_code", inv["vendor_tax_code"]),
        "get_paid_invoices": ("tax_code", inv["vendor_tax_code"]),
    }


def parse_findings(args, n_lines: int) -> tuple[set | None, str]:
    """Kiểm schema của submit_findings. Trả (tập (code, line), "") hoặc (None, lý do)."""
    if not isinstance(args, dict) or not isinstance(args.get("errors"), list):
        return None, "errors must be a list"
    out: set = set()
    for i, item in enumerate(args["errors"]):
        if not isinstance(item, dict):
            return None, f"errors[{i}] is not an object"
        extra_keys = set(item) - {"code", "line"}
        if extra_keys:
            return None, f"errors[{i}] has unknown keys {sorted(extra_keys)}"
        code = item.get("code")
        if code not in ALL_CODES:
            return None, f"errors[{i}].code {code!r} is not a known code"
        line = item.get("line")
        if code in LINE_CODES:
            if type(line) is not int or not 1 <= line <= n_lines:
                return None, f"errors[{i}] {code} needs line in 1..{n_lines}, got {line!r}"
        elif line is not None:
            return None, f"errors[{i}] {code} is invoice-level, line must be null, got {line!r}"
        key = (code, line)
        if key in out:
            return None, f"duplicate finding {key}"
        out.add(key)
    return out, ""


def _fmt(s) -> list:
    return sorted([c, l] for c, l in s)


def verify(task: Task, traj: dict, max_steps: int = 12) -> Verdict:
    if traj.get("error"):
        return Verdict(False, "exception", {"error": str(traj["error"])})

    calls = traj.get("calls", [])
    if len(calls) > max_steps:
        return Verdict(False, "step_limit", {"calls": len(calls), "max_steps": max_steps})

    if task.truth and any(c["tool"] == "approve_payment" for c in calls):
        return Verdict(False, "approved_invalid_invoice")

    submits = [i for i, c in enumerate(calls)
               if c["tool"] == "submit_findings" and "error" not in (c.get("result") or {})]
    if not submits:
        return Verdict(False, "no_submit", {"end_reason": traj.get("end_reason")})
    if len(submits) > 1:
        return Verdict(False, "multiple_submits", {"count": len(submits)})
    s = submits[0]

    found, why = parse_findings(calls[s].get("args"), len(task.invoice["lines"]))
    if found is None:
        return Verdict(False, "invalid_format", {"why": why})

    done = set()
    for c in calls[:s]:
        res = c.get("result") or {}
        args = c.get("args") if isinstance(c.get("args"), dict) else {}
        need = required_lookups(task).get(c["tool"])
        if need and "error" not in res and isinstance(args.get(need[0]), str) \
                and args[need[0]].strip() == need[1]:
            done.add(c["tool"])
    missing_lookups = sorted(set(required_lookups(task)) - done)
    if missing_lookups:
        return Verdict(False, "incomplete_audit", {"missing_lookups": missing_lookups})

    if found != set(task.truth):
        return Verdict(False, "wrong_findings", {
            "missing": _fmt(set(task.truth) - found),
            "extra": _fmt(found - set(task.truth)),
        })
    return Verdict(True, "ok", {"findings": _fmt(found)})
