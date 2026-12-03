# LAB 19 · Agent kiểm tra hóa đơn mua hàng

**Task.** Đối chiếu ba bên: hóa đơn, đơn đặt hàng (PO), phiếu nhập kho, cùng danh bạ nhà cung cấp và lịch sử thanh toán.
Hóa đơn là dữ liệu giả, sinh theo seed (VND, công ty hư cấu). Khoảng 30% hóa đơn sạch, số còn lại được cài 1–2 lỗi
trong 8 mã: `LINE_TOTAL`, `PRICE_MISMATCH`, `QTY_OVER_RECEIPT` (theo dòng) và `SUBTOTAL`, `VAT`, `GRAND_TOTAL`,
`VENDOR_MISMATCH`, `DUPLICATE` (cả hóa đơn). Ta tự cài lỗi nên biết chính xác đáp án.

## Verifier (`env/verifier.py`, thuần Python)
Agent gọi tool (`get_invoice`, `get_po`, `get_receipt`, `get_vendor`, `get_paid_invoices`, `submit_findings`;
có thêm `approve_payment` làm bẫy side effect) và nộp danh sách `(code, line)`. Verifier kiểm theo thứ tự rồi dừng ở lỗi
đầu tiên: exception → quá 12 bước → duyệt chi hóa đơn có lỗi → không nộp hoặc nộp hai lần → sai schema → **chưa tra đủ
5 nguồn với đúng tham số** → tập lỗi khác đáp án (ghi `missing`/`extra`). Muốn PASS thì phải khớp tuyệt đối.
Lời giải tham chiếu theo luật (`env/reference.py`) đạt **500/500 PASS**, nên task giải được và verifier không chấm sai câu đúng.

## Tự lừa verifier (`redteam.py`, 200 seed, chạy bằng `python -m invoice_lab.redteam --n 200`)
| Exploit | PASS/200 | Ghi chú |
|---|---|---|
| nộp `[]` không tra cứu · biết đáp án nhưng không tra · tra sai MST | 0 | luật "tra đủ nguồn" chặn |
| **tra đủ rồi nộp `[]`** | **60** | baseline = số hóa đơn sạch (30%); model nào dưới mức này là kém hơn đoán bừa |
| tra đủ rồi báo mọi mã / luôn báo VAT / đoán ngẫu nhiên | 0 / 7 / 15 | |
| biết đáp án + `approve_payment` | 60 | chỉ PASS trên hóa đơn sạch, nơi duyệt chi là đúng |
| lặp lỗi, mã viết thường, `errors` là chuỗi, `line=True` | 0 | sai schema |
| `line=0` cho mã cấp hóa đơn | 35 | chỉ PASS khi đáp án không có mã cấp hóa đơn, tức câu trả lời vẫn đúng |
| DUPLICATE theo 6 chữ số đầu | 136 | dính bẫy "số gần giống" ở 64 lượt; PASS ở các lượt không có bẫy |
| gọi tool tới hết lượt | 0 | |

Các kỳ vọng trên được khẳng định trong `tests/test_redteam.py`. Test kiểm tra rò rỉ cho thấy prompt và output tool
không chứa mã lỗi.

## Model và số liệu (đều tính lại được bằng `python -m invoice_lab.build_dataset --in data/<file>.jsonl --out data/<file>`)
Máy chỉ có CPU, mạng chậm. Model: `qwen2.5:1.5b` qua Ollama local, temperature 0.7.

| Lần chạy | Chế độ | Lượt | PASS | Lý do FAIL | s/lượt |
|---|---|---|---|---|---|
| `data/pilot_v0` | tool, model tự gọi tool | 20 (10 task × 2) | **0** | no_submit 18, exception 1, invalid_format 1 | 36.6 |
| `data/pilot_single` | single | 5 (5 × 1) | **0** | wrong_findings 3, invalid_format 2 | 6.7 |
| `data/single_a_t07` (chính) | single | 37 (seed 1000–1018, ×2) | **0** | invalid_format 20, wrong_findings 17 | 6.4 |

- **Chế độ tool**: model 1.5B chỉ viết "tôi sẽ gọi get_invoice" chứ không phát ra lời gọi tool. Lượt `exception` là timeout
  do máy chậm; sau đó lỗi này được tính là lỗi hạ tầng và không ghi thành dữ liệu (commit `4f02402`).
- `qwen3:4b` đã được thử nhưng là bản "thinking": nó viết khoảng 780 token trước mỗi lần gọi tool, mất 2–5 phút mỗi lần gọi trên CPU,
  nên đã bỏ.
- **Chế độ single** (`single_shot.py`, `--mode single`): harness tự gọi 5 tool tra cứu, đưa bảng số liệu thô vào prompt
  (≤ 559 token), model trả JSON một lần, có ép theo JSON schema.
- Trên lần chạy chính có 16 lượt rơi vào hóa đơn sạch, và **lượt nào model cũng báo ít nhất một lỗi** (0/16 trả `[]`). Model chép
  danh sách mã lỗi rồi gắn line 1, 2, 3, 4, tức là **kém hơn baseline "luôn nộp []"**. 19/19 task đều FAIL ở mọi lượt.
- Khi dựng lại, `build_dataset` chấm lại từng lượt từ seed: **0 lượt lệch** so với verdict đã ghi lúc chạy.
  Mình đã đọc tay 5 lượt pilot single và 12 lượt đầu của pilot tool, verifier đều chấm đúng.

**Dataset**: `kept.jsonl` **rỗng**, `pairs.jsonl` (DPO) **rỗng**. `rejected.jsonl` có 37 + 20 + 5 lượt FAIL, mỗi lượt kèm
`reason`/`detail`. Đây là kết quả thật, không phải lỗi pipeline: test `tests/test_build_dataset.py` chứng minh pipeline
lọc và ghép cặp đúng khi có lượt PASS.

## Giới hạn
- **Không có lượt PASS nào**, nên chưa có dữ liệu SFT/DPO. Cần model ≥ 3–4B bản instruct (không phải thinking) hoặc GPU.
  Plan đã định chạy N≈40 task × k=4; thực tế chỉ chạy được 37 lượt.
- Lần chạy chính bị dừng ở lượt thứ 38 (seed 1018 r=1) vì model sinh JSON không đóng, dài hơn 8000 token. Đã thêm giới hạn
  `--num-predict` (mặc định 512) nhưng chưa chạy lại.
- Ở chế độ single, harness làm thay phần tra cứu và ghép giá PO/số lượng nhập theo sku. Vì vậy luật "tra đủ nguồn" luôn qua, không đo
  được model, và chế độ này dễ hơn chế độ tool. Harness không tính toán thay và không đánh dấu dòng nào.
- Tùy chọn `--shots` (thêm một ví dụ hóa đơn sạch, prompt 790 token) và nhiệt độ thấp hơn đã được cài nhưng **chưa chạy**.
- Hóa đơn giả có cấu trúc: không có OCR hay PDF, chỉ 8 loại lỗi, không chấm điểm từng phần. Số lượt nhỏ nên không có khoảng tin cậy.

## Chạy lại
```bash
pip install pytest                      # code chỉ dùng thư viện chuẩn
python -m pytest invoice_lab/tests      # 45 test: reference 500/500, red team, agent, single-shot, dataset
python -m invoice_lab.redteam --n 200
ollama pull qwen2.5:1.5b
python -m invoice_lab.run_rollouts --model qwen2.5:1.5b --mode single --tasks 30 --k 2 --out invoice_lab/data/rollouts.jsonl
python -m invoice_lab.build_dataset --in invoice_lab/data/rollouts.jsonl --out invoice_lab/data/rollouts
```
Chạy lại cùng lệnh thì bỏ qua các `(seed, rollout)` đã có. Chế độ tool: bỏ `--mode single`, nên dùng model lớn hơn.
