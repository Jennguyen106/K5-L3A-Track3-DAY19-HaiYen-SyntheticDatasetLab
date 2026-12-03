"""Chế độ một lần gọi: harness tự tra 5 nguồn qua tool của env, đưa dữ liệu dạng bảng gọn vào prompt,
model trả về đúng một JSON {"errors": [...]} (ép bằng JSON schema của Ollama), harness nộp bằng submit_findings.

Dùng cho model nhỏ chạy trên CPU (qwen2.5:1.5b): vòng lặp gọi tool nhiều bước quá chậm và model không tự gọi tool được.

Khác với chế độ tool (agent.run_episode), cần nói rõ trong README:
- Việc tra cứu do harness làm, nên luật "phải tra đủ nguồn" của verifier luôn qua; nó không còn đo được model.
- Harness ghép giá PO và SL nhập kho vào cùng dòng theo sku (model không phải tự khớp sku).
- Đầu ra bị ép theo JSON schema, nên lỗi sai định dạng hiếm hơn chế độ tool.
Harness KHÔNG tính toán gì thay model và không nêu lỗi nào: prompt chỉ có số liệu thô.
"""
from __future__ import annotations

import json
import time

from .agent import BackendUnavailable
from .env.generator import ALL_CODES
from .env.tools import InvoiceEnv

SYSTEM_PROMPT = """Bạn kiểm tra hóa đơn mua hàng. Chỉ trả về JSON {"errors": [{"code": ..., "line": ...}]}, danh sách rỗng nếu không có lỗi.
Lỗi theo dòng (line = số dòng):
- LINE_TOTAL: qty × giá khác thành tiền
- PRICE_MISMATCH: giá khác giá PO
- QTY_OVER_RECEIPT: qty lớn hơn SL nhập kho
Lỗi cả hóa đơn (line = null):
- SUBTOTAL: tổng thành tiền các dòng khác subtotal
- VAT: subtotal × VAT% (làm tròn đến đồng) khác vat
- GRAND_TOTAL: subtotal + vat khác total
- VENDOR_MISMATCH: MST không có trong danh bạ, hoặc tên NCC khác tên đăng ký
- DUPLICATE: số hóa đơn có trong danh sách đã thanh toán
Mỗi lỗi báo một lần."""

FINDINGS_SCHEMA = {
    "type": "object",
    "properties": {"errors": {"type": "array", "items": {
        "type": "object",
        "properties": {"code": {"type": "string", "enum": list(ALL_CODES)},
                       "line": {"type": ["integer", "null"]}},
        "required": ["code", "line"]}}},
    "required": ["errors"],
}


def lookup_all(env: InvoiceEnv) -> dict:
    """Gọi 5 tool tra cứu qua env (được ghi vào trajectory như mọi lời gọi khác)."""
    inv = env.step("get_invoice", {"invoice_id": env.task.invoice_id})
    po_no, mst = inv["po_number"], inv["vendor_tax_code"]
    return {"invoice": inv,
            "po": env.step("get_po", {"po_number": po_no}),
            "receipt": env.step("get_receipt", {"po_number": po_no}),
            "vendor": env.step("get_vendor", {"tax_code": mst}),
            "paid": env.step("get_paid_invoices", {"tax_code": mst})}


def format_data(d: dict) -> str:
    """Số liệu thô dạng bảng gọn. Không tính toán, không đánh dấu dòng nào khả nghi."""
    inv, po, rc, vendor, paid = d["invoice"], d["po"], d["receipt"], d["vendor"], d["paid"]
    po_price = {ln["sku"]: ln["unit_price"] for ln in po.get("lines", [])}
    received = {ln["sku"]: ln["qty_received"] for ln in rc.get("lines", [])}
    rows = ["dòng|sku|qty|giá|thành tiền|giá PO|SL nhập kho"]
    for ln in inv["lines"]:
        rows.append(f'{ln["line"]}|{ln["sku"]}|{ln["qty"]}|{ln["unit_price"]}|{ln["amount"]}|'
                    f'{po_price.get(ln["sku"], "-")}|{received.get(ln["sku"], 0)}')
    reg = (f'"{vendor["registered_name"]}"' if vendor.get("found") else "không có trong danh bạ")
    paid_nos = ", ".join(p["invoice_no"] for p in paid.get("paid_invoices", [])) or "(không có)"
    return "\n".join([
        f'Hóa đơn số {inv["invoice_no"]}, NCC "{inv["vendor_name"]}", MST {inv["vendor_tax_code"]}, VAT {inv["vat_rate"]}%',
        *rows,
        f'subtotal={inv["subtotal"]} vat={inv["vat_amount"]} total={inv["total"]}',
        f'Danh bạ: MST {inv["vendor_tax_code"]} → {reg}',
        f"Số hóa đơn đã thanh toán của MST này: {paid_nos}",
    ])


def parse_answer(content: str):
    """JSON model trả về → arguments cho submit_findings. Hỏng thì trả nguyên chuỗi (verifier chấm FAIL)."""
    try:
        return json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return content


EXAMPLE_SEED_START = 900_000  # ngoài vùng seed dùng để chạy (1000+), nên ví dụ không trùng task nào


def _find_example(want) -> tuple[str, str]:
    """Tìm hóa đơn 2 dòng đầu tiên từ EXAMPLE_SEED_START thỏa want(truth); trả (dữ liệu, đáp án JSON)."""
    env = InvoiceEnv()
    for s in range(EXAMPLE_SEED_START, EXAMPLE_SEED_START + 5000):
        env.reset(s)
        if len(env.task.invoice["lines"]) == 2 and want(env.task.truth):
            errors = [{"code": c, "line": l} for c, l in sorted(env.task.truth, key=str)]
            return format_data(lookup_all(env)), json.dumps({"errors": errors}, ensure_ascii=False)
    raise RuntimeError("no example found")


def examples() -> list[dict]:
    """Một ví dụ cố định: hóa đơn sạch → {"errors": []}. Dạy model rằng không phải hóa đơn nào cũng có lỗi.
    (Thêm ví dụ có lỗi thì prompt vượt 800 token: đo được 1063 với hóa đơn 6 dòng.)
    Rủi ro: model có thể học kiểu luôn trả rỗng, nên phải so với baseline "luôn nộp []"."""
    data, answer = _find_example(lambda t: not t)
    return [{"role": "user", "content": data}, {"role": "assistant", "content": answer}]


def run_single_shot(env: InvoiceEnv, client, seed: int, chat_seed: int | None = None,
                    shots: bool = False) -> dict:
    env.reset(seed)
    t0, error, messages = time.perf_counter(), None, []
    try:
        data = lookup_all(env)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *(examples() if shots else []),
                    {"role": "user", "content": format_data(data)}]
        msg = client.chat(messages, [], seed=chat_seed, fmt=FINDINGS_SCHEMA)
        messages.append({"role": "assistant", "content": msg.get("content", "")})
        env.step("submit_findings", parse_answer(msg.get("content", "")))
    except BackendUnavailable:
        raise
    except Exception as e:  # model hoặc harness lỗi → verifier chấm FAIL (exception)
        error = f"{type(e).__name__}: {e}"
    traj = env.trajectory()
    traj["end_reason"] = traj["end_reason"] or ("error" if error else "invalid_answer")
    traj.update(error=error, messages=messages, nudges=0, latency_s=round(time.perf_counter() - t0, 2))
    return traj
