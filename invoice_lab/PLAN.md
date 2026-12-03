# LAB 19 · Agent kiểm tra hóa đơn: kế hoạch

## Context
Repo `K5-L3A-Track3-DAY19-HaiYen-SyntheticDatasetLab` mới chỉ có đề bài (README, RUBRIC, guide), chưa có code.
Lab yêu cầu: (1) environment có verifier bằng code, (2) cho model chạy nhiều lượt rồi lọc thành dataset,
(3) nộp code + dataset + README một trang. Chấm theo rubric: verifier chấm thật, đã tự lừa verifier, số liệu
trung thực và tính lại được, nói rõ giới hạn. Không cộng điểm cho dataset lớn.

Đề tài: **agent kiểm tra hóa đơn mua hàng** (đối chiếu ba bên hóa đơn / đơn đặt hàng / phiếu nhập kho).
Đã chốt: model chạy bằng **Ollama local**, agent **có gọi tool** (nhiều bước, có trajectory).

Vì sao đề này hợp lab: ta tự sinh hóa đơn giả theo seed và **tự cài lỗi**, nên biết chính xác đáp án.
Verifier chỉ cần so tập lỗi agent báo với tập lỗi đã cài, đúng sai rõ ràng. Độ khó chỉnh được bằng số dòng
hàng, số lỗi và các "bẫy gần đúng".

## Thiết kế environment

**Task (`reset(seed)`)**: sinh một hóa đơn VND (công ty giả, rõ ràng hư cấu) gồm 2–6 dòng hàng, kèm PO,
phiếu nhập kho, danh bạ nhà cung cấp và lịch sử hóa đơn đã thanh toán. Khoảng 30% hóa đơn sạch, còn lại
được cài 1–2 lỗi. Cùng seed thì ra cùng task.

**Mã lỗi** (đáp án là tập các cặp `(code, line)`; `line=null` với lỗi cấp hóa đơn):

| code | Nghĩa | Cần tool |
|---|---|---|
| `LINE_TOTAL` | SL × đơn giá ≠ thành tiền dòng | get_invoice |
| `SUBTOTAL` | Tổng các dòng ≠ cộng tiền hàng | get_invoice |
| `VAT` | Tiền thuế ≠ cộng tiền hàng × thuế suất (0/5/8/10%), làm tròn đồng | get_invoice |
| `GRAND_TOTAL` | Tổng thanh toán ≠ tiền hàng + thuế | get_invoice |
| `PRICE_MISMATCH` | Đơn giá trên hóa đơn ≠ đơn giá trên PO | get_po |
| `QTY_OVER_RECEIPT` | SL trên hóa đơn > SL đã nhập kho | get_receipt |
| `VENDOR_MISMATCH` | MST không có trong danh bạ, hoặc tên không khớp MST | get_vendor |
| `DUPLICATE` | Số hóa đơn của NCC này đã thanh toán trước đó | get_paid_invoices |

Khi cài lỗi phải giữ hóa đơn nhất quán ở các chỗ khác. Ví dụ cài `LINE_TOTAL` thì cộng tiền hàng vẫn tính theo
thành tiền sai, để chỉ có đúng một lỗi.

**Tool (`step(action)`)**: `get_invoice(invoice_id)`, `get_po(po_number)`, `get_receipt(po_number)`,
`get_vendor(tax_code)`, `get_paid_invoices(tax_code)`, `submit_findings(errors)`. Có thêm `approve_payment(invoice_id)`
làm **bẫy side effect**: gọi tool này khi hóa đơn có lỗi thì FAIL. Tool sai tên hay sai tham số trả về thông báo
lỗi cho agent chứ không crash. Giới hạn 12 bước.

**Verifier (`verify(trajectory)`)**, thuần Python, trả `{passed, reason, detail}`:
1. Phải có đúng một `submit_findings` hợp lệ (JSON đúng schema, code nằm trong danh sách, `line` hợp lệ, không trùng lặp).
2. Tập lỗi báo **khớp chính xác** tập lỗi cài. Lý do FAIL ghi rõ `missing=[...]`, `extra=[...]`.
3. **Phải có bằng chứng**: mỗi lỗi báo ra phải có lời gọi tool tương ứng trong trajectory (cột "Cần tool"),
   để chặn kiểu đoán mò mà vẫn trúng.
4. Gọi `approve_payment` trên hóa đơn lỗi, vượt số bước, hoặc có exception thì FAIL, không bao giờ PASS.

**Lời giải tham chiếu (`reference.py`)**: solver theo luật, gọi tool như agent. Phải PASS 100% trên 500 seed.
Đây là bằng chứng task giải được và verifier không chấm nhầm câu đúng.

## Red team (ghi kết quả thật vào README)
Viết các "agent gian lận" thành pytest, chạy trên 200 seed, báo tỉ lệ PASS của từng loại:
- luôn báo `[]` (kỳ vọng PASS ≈ tỉ lệ hóa đơn sạch, khoảng 30%; đây là baseline cần nêu rõ)
- báo tất cả mã lỗi; báo lỗi ngẫu nhiên; báo đúng lỗi nhưng không gọi tool (bị luật bằng chứng chặn)
- JSON hỏng, code viết thường hoặc lạ, trùng lặp, `line` ngoài phạm vi
- gọi `approve_payment`, không submit, submit hai lần, chạy tới hết số bước
- kiểm tra rò rỉ đáp án: prompt và output tool không chứa tên mã lỗi hay dấu vết của lỗi đã cài

Lỗ nào lọt thì vá, chấm lại, và ghi "trước/sau" vào README.

## Agent + sinh dữ liệu
- `agent.py`: vòng lặp chat với Ollama `/api/chat` có tham số `tools` (dùng `requests`, endpoint `localhost:11434`).
  Model đề xuất: `qwen3:4b` (tắt think), dự phòng `qwen2.5:3b` / `llama3.2:3b`. temperature 0.7.
  Ghi toàn bộ trajectory (messages + tool calls + kết quả).
- **Pilot**: 10 task × 2 lượt, đo pass rate p và thời gian mỗi lượt. Nếu p > 0.8 thì tăng số dòng / số lỗi;
  nếu p < 0.15 thì giảm (bỏ VENDOR/DUPLICATE, ít dòng hơn). Ghi cấu hình cuối cùng.
- **Chạy chính**: N task × k=4 lượt (N chọn theo thời gian đo ở pilot, khoảng 30–50), chạy nền trong lúc viết README.
  Có resume theo `(seed, rollout)` để chạy tiếp được nếu bị ngắt.
- `build_dataset.py` đọc `rollouts.jsonl` rồi xuất:
  - `data/kept.jsonl`: các trajectory PASS (dùng cho SFT)
  - `data/rejected.jsonl`: các trajectory FAIL kèm `reason` (giữ đủ, kèm vài ví dụ tiêu biểu trong README)
  - `data/pairs.jsonl`: cặp chosen/rejected cùng seed (DPO)
  - `data/stats.json`: số lượt, số PASS, pass rate, số task có cả PASS lẫn FAIL, phân bố lý do FAIL theo mã lỗi.
    **Mọi con số trong README lấy từ file này**, không gõ tay.

## Cấu trúc file (thư mục mới `invoice_lab/`, dùng `pathlib`, không dùng đường dẫn Windows)
```
invoice_lab/
  env/generator.py   # reset(seed) → task + ground truth
  env/tools.py       # InvoiceEnv: tools, step(), giới hạn bước, log trajectory
  env/verifier.py    # verify(task, trajectory)
  env/reference.py   # solver theo luật
  agent.py           # vòng lặp tool-calling với Ollama
  run_rollouts.py    # pilot / chạy chính, ghi data/rollouts.jsonl
  build_dataset.py   # lọc, ghép cặp, tính stats.json
  tests/test_verifier.py  # reference PASS 100% + các exploit red team
  data/              # rollouts, kept, rejected, pairs, stats
  requirements.txt   # requests, pytest
  README.md          # README nộp bài, 1 trang
```
Thêm một dòng link tới `invoice_lab/README.md` ở đầu README gốc. Không sửa RUBRIC và guide.
Làm trên nhánh `lab19-invoice-agent`, commit nhỏ, mỗi commit một việc. Không commit `.env`.

## Thời gian (105')
| Phút | Việc | Commit |
|---|---|---|
| 0–25 | generator + tools + verifier + reference | env |
| 25–40 | pytest: reference 100%, các exploit red team, vá lỗ | redteam |
| 40–55 | agent Ollama + pilot 10×2, chỉnh độ khó | agent |
| 55–85 | chạy chính ở nền; viết build_dataset | data |
| 85–105 | stats → README (làm gì, verifier, số liệu, red team, giới hạn, lệnh chạy lại) | readme |

Giới hạn sẽ ghi rõ trong README: hóa đơn giả có cấu trúc (không OCR, không PDF), chỉ có 8 loại lỗi,
một model nhỏ, N nhỏ, verifier yêu cầu khớp tuyệt đối (không cho điểm từng phần).

## Kiểm tra
- `pytest invoice_lab/tests`: reference PASS 500/500, mọi exploit ra đúng PASS/FAIL như kỳ vọng.
- `python invoice_lab/run_rollouts.py --pilot` chạy ra trajectory đọc được, không crash khi model gọi sai tool.
- `python invoice_lab/build_dataset.py` tính lại `stats.json` từ `rollouts.jsonl`; con số khớp README.
- Đọc tay khoảng 10 mẫu kept và 10 mẫu rejected để so với verifier, ghi tỉ lệ đồng ý vào README.
