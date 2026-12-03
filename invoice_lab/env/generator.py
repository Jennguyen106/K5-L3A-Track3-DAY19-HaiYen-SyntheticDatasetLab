"""Sinh task kiểm tra hóa đơn theo seed.

Mỗi task gồm một hóa đơn VND, đơn đặt hàng (PO), phiếu nhập kho, danh bạ nhà cung cấp và
lịch sử hóa đơn đã thanh toán. Một số hóa đơn được cài lỗi; tập lỗi đã cài là đáp án (`truth`).
Mọi công ty, mã số thuế và số hóa đơn đều là hư cấu.

Cùng seed (và cùng difficulty) luôn cho cùng task.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

# Mã lỗi theo dòng hàng (line = số thứ tự dòng, từ 1) và theo cả hóa đơn (line = None).
LINE_CODES = ("LINE_TOTAL", "PRICE_MISMATCH", "QTY_OVER_RECEIPT")
INVOICE_CODES = ("SUBTOTAL", "VAT", "GRAND_TOTAL", "VENDOR_MISMATCH", "DUPLICATE")
ALL_CODES = LINE_CODES + INVOICE_CODES

VAT_RATES = (5, 8, 10)

VENDORS = [
    ("0310000001", "Công ty TNHH Văn phòng phẩm Sao Mai"),
    ("0310000002", "Công ty CP Thiết bị Bình Minh"),
    ("0310000003", "Công ty TNHH Thực phẩm Đồng Xanh"),
    ("0310000004", "Công ty TNHH In ấn Hải Âu"),
    ("0310000005", "Công ty CP Vật tư Kỹ thuật Trường An"),
    ("0310000006", "Công ty TNHH Điện máy Phương Nam"),
    ("0310000007", "Công ty TNHH Bao bì Lam Sơn"),
    ("0310000008", "Công ty CP Hóa chất Ngọc Lan"),
]

# (sku, mô tả, đơn vị, giá cơ sở VND)
PRODUCTS = [
    ("SP-A4", "Giấy A4 70gsm", "ram", 68_000),
    ("SP-BUT", "Bút bi xanh hộp 20 cây", "hộp", 54_000),
    ("SP-MUC", "Mực in laser đen", "hộp", 1_250_000),
    ("SP-GHE", "Ghế xoay văn phòng", "cái", 1_890_000),
    ("SP-BAN", "Bàn làm việc 1m2", "cái", 2_450_000),
    ("SP-CAP", "Cáp mạng Cat6 305m", "cuộn", 2_150_000),
    ("SP-CHUOT", "Chuột không dây", "cái", 189_000),
    ("SP-PHIM", "Bàn phím có dây", "cái", 245_000),
    ("SP-NUOC", "Nước uống đóng bình 19L", "bình", 62_000),
    ("SP-CAFE", "Cà phê hạt rang 1kg", "gói", 320_000),
    ("SP-THUNG", "Thùng carton 5 lớp", "cái", 18_500),
    ("SP-BANGKEO", "Băng keo trong 5cm", "cuộn", 21_000),
    ("SP-GANG", "Găng tay nitrile hộp 100", "hộp", 115_000),
    ("SP-CON", "Cồn 70 độ can 5L", "can", 230_000),
]

DELTAS = (1_000, 9_000, 10_000, 90_000, 100_000, 900_000)


@dataclass(frozen=True)
class Difficulty:
    min_lines: int = 2
    max_lines: int = 6
    # xác suất số lỗi cài: 0, 1, 2
    p_errors: tuple[float, float, float] = (0.30, 0.45, 0.25)
    shuffle_po: bool = True  # PO liệt kê dòng theo thứ tự khác hóa đơn → phải khớp theo sku
    p_partial_receipt: float = 0.3  # xác suất một dòng chỉ nhập kho một phần
    p_near_duplicate: float = 0.4  # lịch sử có số hóa đơn gần giống (bẫy DUPLICATE)


@dataclass
class Task:
    seed: int
    invoice_id: str
    invoice: dict
    po: dict
    receipt: dict
    vendors: dict  # tax_code -> name
    paid_invoices: dict  # tax_code -> list[dict]
    truth: frozenset  # {(code, line|None)}
    difficulty: Difficulty = field(default_factory=Difficulty)


def vat_of(subtotal: int, rate: int) -> int:
    """Tiền thuế làm tròn đến đồng, .5 làm tròn lên."""
    return (subtotal * rate + 50) // 100


def _delta(rng: random.Random, base: int) -> int:
    d = rng.choice(DELTAS)
    if rng.random() < 0.5 and base - d > 0:
        return -d
    return d


def _choose_errors(rng: random.Random, n_lines: int, diff: Difficulty) -> set:
    n = rng.choices((0, 1, 2), weights=diff.p_errors)[0]
    codes: list[str] = []
    while len(codes) < n:
        c = rng.choice(ALL_CODES)
        if c in codes:
            continue
        # tra lịch sử theo MST; MST lạ thì không có lịch sử → không ghép với DUPLICATE
        if {c, *codes} >= {"VENDOR_MISMATCH", "DUPLICATE"}:
            continue
        codes.append(c)
    return {(c, rng.randint(1, n_lines) if c in LINE_CODES else None) for c in codes}


def generate(seed: int, difficulty: Difficulty | None = None) -> Task:
    diff = difficulty or Difficulty()
    rng = random.Random(seed)

    tax_code, vendor_name = rng.choice(VENDORS)
    n_lines = rng.randint(diff.min_lines, diff.max_lines)
    products = rng.sample(PRODUCTS, n_lines)
    rate = rng.choice(VAT_RATES)

    po_number = f"PO-{seed:06d}"
    invoice_id = f"INV-{seed:06d}"
    invoice_no = f"{rng.randint(1, 9_999_999):07d}"
    month = rng.randint(1, 11)
    po_date = f"2026-{month:02d}-{rng.randint(1, 20):02d}"
    inv_date = f"2026-{month + 1:02d}-{rng.randint(1, 28):02d}"

    po_lines, rc_lines, inv_lines = [], [], []
    for sku, desc, unit, base in products:
        price = int(base * rng.uniform(0.9, 1.1)) // 500 * 500
        qty = rng.randint(1, 50)
        received = qty
        if qty > 1 and rng.random() < diff.p_partial_receipt:
            received = qty - rng.randint(1, min(5, qty - 1))
        po_lines.append({"sku": sku, "description": desc, "unit": unit, "qty": qty, "unit_price": price})
        rc_lines.append({"sku": sku, "qty_received": received})
        inv_lines.append({"sku": sku, "description": desc, "unit": unit, "qty": received, "unit_price": price})

    truth = _choose_errors(rng, n_lines, diff)
    codes = {c: line for c, line in truth}

    # --- lỗi theo dòng: đổi số liệu dòng, phần còn lại tính nhất quán theo số đã in ---
    if "PRICE_MISMATCH" in codes:
        ln = inv_lines[codes["PRICE_MISMATCH"] - 1]
        bump = int(ln["unit_price"] * rng.uniform(0.04, 0.15)) // 500 * 500 or 500
        ln["unit_price"] += bump
    if "QTY_OVER_RECEIPT" in codes:
        ln = inv_lines[codes["QTY_OVER_RECEIPT"] - 1]
        ln["qty"] += rng.randint(1, 3)
    for ln in inv_lines:
        ln["amount"] = ln["qty"] * ln["unit_price"]
    if "LINE_TOTAL" in codes:
        ln = inv_lines[codes["LINE_TOTAL"] - 1]
        ln["amount"] += _delta(rng, ln["amount"])

    for i, ln in enumerate(inv_lines, start=1):
        ln["line"] = i

    subtotal = sum(ln["amount"] for ln in inv_lines)
    if "SUBTOTAL" in codes:
        subtotal += _delta(rng, subtotal)
    vat = vat_of(subtotal, rate)
    if "VAT" in codes:
        wrong_rates = [r for r in VAT_RATES if r != rate and vat_of(subtotal, r) != vat]
        if wrong_rates and rng.random() < 0.5:
            vat = vat_of(subtotal, rng.choice(wrong_rates))  # tính nhầm thuế suất
        else:
            vat += _delta(rng, vat)
    total = subtotal + vat
    if "GRAND_TOTAL" in codes:
        total += _delta(rng, total)

    # --- nhà cung cấp ---
    vendors = dict(VENDORS)
    inv_tax_code, inv_vendor_name = tax_code, vendor_name
    if "VENDOR_MISMATCH" in codes:
        if rng.random() < 0.5:
            while inv_tax_code in vendors:
                inv_tax_code = f"03{rng.randint(10_000_000, 99_999_999)}"
        else:
            inv_vendor_name = rng.choice([n for t, n in VENDORS if t != tax_code])

    # --- lịch sử thanh toán của MST thật ---
    history = []
    used = {invoice_no}
    for _ in range(rng.randint(1, 4)):
        no = invoice_no
        while no in used:
            no = f"{rng.randint(1, 9_999_999):07d}"
        used.add(no)
        history.append(no)
    if rng.random() < diff.p_near_duplicate:
        near = invoice_no[:-1] + str((int(invoice_no[-1]) + rng.randint(1, 9)) % 10)
        history.append(near)
    if "DUPLICATE" in codes:
        history.append(invoice_no)
    rng.shuffle(history)
    paid = {tax_code: [
        {"invoice_no": no, "paid_date": f"2026-{rng.randint(1, month):02d}-{rng.randint(1, 28):02d}",
         "total": rng.randint(5, 900) * 10_000}
        for no in history
    ]}
    for t, _ in VENDORS:
        if t != tax_code:
            paid[t] = [{"invoice_no": f"{rng.randint(1, 9_999_999):07d}",
                        "paid_date": "2026-01-15", "total": rng.randint(5, 900) * 10_000}]

    po_view = list(po_lines)
    if diff.shuffle_po:
        rng.shuffle(po_view)

    invoice = {
        "invoice_id": invoice_id,
        "invoice_no": invoice_no,
        "date": inv_date,
        "vendor_name": inv_vendor_name,
        "vendor_tax_code": inv_tax_code,
        "po_number": po_number,
        "currency": "VND",
        "lines": [{k: ln[k] for k in ("line", "sku", "description", "unit", "qty", "unit_price", "amount")}
                  for ln in inv_lines],
        "subtotal": subtotal,
        "vat_rate": rate,
        "vat_amount": vat,
        "total": total,
    }
    po = {"po_number": po_number, "date": po_date, "vendor_tax_code": tax_code, "lines": po_view}
    receipt = {"po_number": po_number, "lines": rc_lines}

    return Task(seed=seed, invoice_id=invoice_id, invoice=invoice, po=po, receipt=receipt,
                vendors=vendors, paid_invoices=paid, truth=frozenset(truth), difficulty=diff)
