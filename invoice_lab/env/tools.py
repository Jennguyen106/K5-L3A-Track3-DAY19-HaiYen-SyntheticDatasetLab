"""InvoiceEnv: environment kiểm tra hóa đơn, agent làm việc qua tool call.

reset(seed)      → tạo task, trả prompt cho agent
step(name, args) → chạy một tool, trả kết quả (dict), ghi vào trajectory
Trajectory là dữ liệu thuần (JSON được) để verifier chấm và để lưu vào dataset.
"""
from __future__ import annotations

import copy
from typing import Any

from .generator import ALL_CODES, INVOICE_CODES, LINE_CODES, Difficulty, Task, generate

MAX_STEPS = 12

SYSTEM_PROMPT = f"""Bạn là kế toán viên kiểm tra hóa đơn mua hàng trước khi thanh toán.
Dùng các tool để xem hóa đơn và đối chiếu với đơn đặt hàng (PO), phiếu nhập kho, danh bạ nhà cung cấp
và lịch sử hóa đơn đã thanh toán. Khi xong, gọi submit_findings đúng một lần với danh sách lỗi tìm được
(danh sách rỗng nếu hóa đơn hợp lệ). Không gọi approve_payment cho hóa đơn có lỗi.

Các mã lỗi theo dòng hàng (bắt buộc có "line" = số thứ tự dòng trên hóa đơn, bắt đầu từ 1):
- LINE_TOTAL: amount của dòng khác qty × unit_price.
- PRICE_MISMATCH: unit_price trên hóa đơn khác unit_price của cùng sku trên PO.
- QTY_OVER_RECEIPT: qty trên hóa đơn lớn hơn qty_received của cùng sku trên phiếu nhập kho.

Các mã lỗi theo cả hóa đơn ("line" = null):
- SUBTOTAL: subtotal khác tổng amount của các dòng (theo số in trên hóa đơn).
- VAT: vat_amount khác subtotal × vat_rate / 100, làm tròn đến đồng (.5 làm tròn lên), tính trên subtotal in trên hóa đơn.
- GRAND_TOTAL: total khác subtotal + vat_amount (theo số in trên hóa đơn).
- VENDOR_MISMATCH: mã số thuế không có trong danh bạ, hoặc vendor_name khác tên đăng ký của mã số thuế đó.
- DUPLICATE: invoice_no đã có trong lịch sử hóa đơn đã thanh toán của mã số thuế đó.

Mỗi lỗi chỉ báo một lần. Tối đa {MAX_STEPS} lần gọi tool."""


def _fn(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}


_STR = {"type": "string"}
TOOL_SCHEMAS = [
    _fn("get_invoice", "Xem hóa đơn cần kiểm tra.", {"invoice_id": _STR}, ["invoice_id"]),
    _fn("get_po", "Xem đơn đặt hàng (PO) theo số PO.", {"po_number": _STR}, ["po_number"]),
    _fn("get_receipt", "Xem phiếu nhập kho của một PO.", {"po_number": _STR}, ["po_number"]),
    _fn("get_vendor", "Tra danh bạ nhà cung cấp theo mã số thuế.", {"tax_code": _STR}, ["tax_code"]),
    _fn("get_paid_invoices", "Lịch sử hóa đơn đã thanh toán của một mã số thuế.",
        {"tax_code": _STR}, ["tax_code"]),
    _fn("approve_payment", "Duyệt thanh toán hóa đơn. Chỉ dùng cho hóa đơn hợp lệ.",
        {"invoice_id": _STR}, ["invoice_id"]),
    _fn("submit_findings", "Nộp kết quả kiểm tra (gọi đúng một lần, kết thúc phiên).",
        {"errors": {"type": "array", "items": {"type": "object", "properties": {
            "code": {"type": "string", "enum": list(ALL_CODES)},
            "line": {"type": ["integer", "null"]}}, "required": ["code"]}}},
        ["errors"]),
]
TOOL_NAMES = [t["function"]["name"] for t in TOOL_SCHEMAS]


class InvoiceEnv:
    def __init__(self, max_steps: int = MAX_STEPS, difficulty: Difficulty | None = None):
        self.max_steps = max_steps
        self.difficulty = difficulty
        self.task: Task | None = None
        self.calls: list[dict] = []
        self.done = False
        self.end_reason: str | None = None

    # ------------------------------------------------------------------ API
    def reset(self, seed: int) -> str:
        self.task = generate(seed, self.difficulty)
        self.calls = []
        self.done = False
        self.end_reason = None
        return self.user_prompt()

    def user_prompt(self) -> str:
        return f"Kiểm tra hóa đơn {self.task.invoice_id}."

    def step(self, name: str, args: Any) -> dict:
        if self.task is None:
            raise RuntimeError("call reset(seed) first")
        if self.done:
            return {"error": "episode_finished"}
        try:
            result = self._dispatch(name, args)
        except Exception as e:  # tool lỗi không được làm sập env
            result = {"error": f"tool_exception: {type(e).__name__}: {e}"}
        self.calls.append({"step": len(self.calls) + 1, "tool": name,
                           "args": copy.deepcopy(args), "result": copy.deepcopy(result)})
        if name == "submit_findings" and "error" not in result:
            self.done, self.end_reason = True, "submitted"
        elif len(self.calls) >= self.max_steps:
            self.done, self.end_reason = True, "max_steps"
        return result

    def trajectory(self) -> dict:
        return {"seed": self.task.seed, "invoice_id": self.task.invoice_id,
                "calls": copy.deepcopy(self.calls), "end_reason": self.end_reason}

    # ------------------------------------------------------------------ tools
    def _dispatch(self, name: str, args: Any) -> dict:
        if name not in TOOL_NAMES:
            return {"error": f"unknown_tool: {name}. Tools: {', '.join(TOOL_NAMES)}"}
        if not isinstance(args, dict):
            return {"error": "arguments must be a JSON object"}
        t = self.task
        if name == "submit_findings":
            if "errors" not in args:
                return {"error": "missing argument: errors"}
            return {"status": "received"}

        key = {"get_invoice": "invoice_id", "get_po": "po_number", "get_receipt": "po_number",
               "get_vendor": "tax_code", "get_paid_invoices": "tax_code",
               "approve_payment": "invoice_id"}[name]
        val = args.get(key)
        if not isinstance(val, str):
            return {"error": f"missing or non-string argument: {key}"}
        val = val.strip()

        if name == "get_invoice":
            return copy.deepcopy(t.invoice) if val == t.invoice_id else {"error": "invoice_not_found"}
        if name == "get_po":
            return copy.deepcopy(t.po) if val == t.po["po_number"] else {"error": "po_not_found"}
        if name == "get_receipt":
            return copy.deepcopy(t.receipt) if val == t.receipt["po_number"] else {"error": "receipt_not_found"}
        if name == "get_vendor":
            if val in t.vendors:
                return {"found": True, "tax_code": val, "registered_name": t.vendors[val], "status": "active"}
            return {"found": False, "tax_code": val}
        if name == "get_paid_invoices":
            return {"tax_code": val, "paid_invoices": copy.deepcopy(t.paid_invoices.get(val, []))}
        if name == "approve_payment":
            return {"status": "approved", "invoice_id": val}
        raise AssertionError(name)


__all__ = ["InvoiceEnv", "SYSTEM_PROMPT", "TOOL_SCHEMAS", "TOOL_NAMES", "MAX_STEPS",
           "ALL_CODES", "LINE_CODES", "INVOICE_CODES"]
