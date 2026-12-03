"""Vòng lặp agent: model (qua Ollama /api/chat có tools) gọi tool của InvoiceEnv tới khi nộp kết quả.

Chỉ dùng thư viện chuẩn (urllib). Client là bất kỳ object nào có chat(messages, tools) -> message,
nên test được bằng client giả không cần mạng.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request

from .env.tools import SYSTEM_PROMPT, TOOL_SCHEMAS, InvoiceEnv

MAX_NUDGES = 4
LOOKUP_TOOLS = ("get_invoice", "get_po", "get_receipt", "get_vendor", "get_paid_invoices")


def nudge(env: InvoiceEnv) -> str:
    """Lời nhắc khi model trả lời bằng chữ mà không gọi tool.

    Chỉ nêu TÊN các tool tra cứu chưa gọi thành công (agent tự thấy được từ lịch sử hội thoại),
    không nêu giá trị tham số hay gợi ý lỗi nào, nên không rò rỉ đáp án.
    """
    called = {c["tool"] for c in env.calls if "error" not in (c.get("result") or {})}
    missing = [t for t in LOOKUP_TOOLS if t not in called]
    if missing:
        return (f"Chưa tra: {', '.join(missing)}. Không viết giải thích, trả lời bằng đúng một lời gọi tool; "
                "lấy tham số từ dữ liệu đã nhận được.")
    return ('Đã tra đủ nguồn. Gọi submit_findings với "errors" là một danh sách '
            '(danh sách rỗng nếu hóa đơn hợp lệ).')


class BackendUnavailable(RuntimeError):
    """Không kết nối được tới model server: lỗi hạ tầng, không ghi thành dữ liệu."""


class OllamaClient:
    def __init__(self, model: str, host: str = "http://localhost:11434", temperature: float = 0.7,
                 think: bool | None = None, timeout: float = 600,
                 num_predict: int | None = None):
        self.model, self.host, self.temperature = model, host.rstrip("/"), temperature
        self.think, self.timeout = think, timeout
        self.num_predict = num_predict  # chặn model sinh vô hạn (đã gặp: JSON 8000+ token không đóng)

    def chat(self, messages: list[dict], tools: list[dict], seed: int | None = None,
             fmt: dict | str | None = None) -> dict:
        """fmt: JSON schema (hoặc "json") để Ollama ép đầu ra theo cấu trúc."""
        body = {"model": self.model, "messages": messages, "stream": False,
                "options": {"temperature": self.temperature}}
        if self.num_predict:
            body["options"]["num_predict"] = self.num_predict
        if tools:
            body["tools"] = tools
        if fmt is not None:
            body["format"] = fmt
        if seed is not None:
            body["options"]["seed"] = seed
        if self.think is not None:
            body["think"] = self.think
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        for attempt in (1, 2):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode("utf-8"))["message"]
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"ollama HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from e
            except TimeoutError as e:
                # máy chậm là lỗi hạ tầng, không phải lỗi của model: thử lại một lần rồi dừng
                if attempt == 2:
                    raise BackendUnavailable(f"{self.host} timed out after {self.timeout}s twice") from e
            except (urllib.error.URLError, ConnectionError) as e:
                if isinstance(getattr(e, "reason", None), TimeoutError) and attempt == 1:
                    continue
                raise BackendUnavailable(f"cannot reach {self.host}: {e}") from e

    def check(self) -> None:
        """Kiểm tra server chạy và đã có model, báo lỗi dễ hiểu nếu chưa."""
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=10) as r:
                names = {m["name"] for m in json.loads(r.read().decode("utf-8"))["models"]}
        except (urllib.error.URLError, ConnectionError) as e:
            raise BackendUnavailable(f"Ollama chưa chạy ở {self.host} ({e}). Cài Ollama rồi chạy `ollama serve`.") from e
        if self.model not in names and f"{self.model}:latest" not in names:
            raise BackendUnavailable(f"Chưa có model {self.model}. Chạy: ollama pull {self.model}. "
                                     f"Đang có: {sorted(names) or 'không có model nào'}")

    def config(self) -> dict:
        return {"backend": "ollama", "model": self.model, "temperature": self.temperature, "think": self.think,
                "num_predict": self.num_predict}


_JSON_CALL = re.compile(r"\{.*\}", re.S)


def extract_tool_calls(msg: dict) -> list[tuple[str, object]]:
    """Lấy (tên tool, arguments) từ message. Hỗ trợ tool_calls chuẩn, và dự phòng model in JSON
    {"name": ..., "arguments": ...} vào content (model nhỏ hay làm vậy)."""
    out = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                pass  # giữ nguyên chuỗi: env trả lỗi, verifier chấm invalid
        out.append((fn.get("name", ""), args))
    if out:
        return out
    m = _JSON_CALL.search(msg.get("content") or "")
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return []
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            return [(obj["name"], obj.get("arguments", obj.get("parameters", {})))]
    return []


def run_episode(env: InvoiceEnv, client, seed: int, chat_seed: int | None = None) -> dict:
    """Chạy một lượt. Trả trajectory (dữ liệu thuần) gồm tool calls, messages và lỗi nếu có."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": env.reset(seed)}]
    nudges, error, t0 = 0, None, time.perf_counter()
    try:
        while not env.done:
            msg = client.chat(messages, TOOL_SCHEMAS, seed=chat_seed)
            calls = extract_tool_calls(msg)
            messages.append({k: msg[k] for k in ("role", "content", "tool_calls") if k in msg})
            if not calls:
                if nudges >= MAX_NUDGES:
                    break
                nudges += 1
                messages.append({"role": "user", "content": nudge(env)})
                continue
            for name, args in calls:
                if env.done:
                    break
                result = env.step(name, args)
                messages.append({"role": "tool", "tool_name": name,
                                 "content": json.dumps(result, ensure_ascii=False)})
    except BackendUnavailable:
        raise
    except Exception as e:  # model lỗi → verifier chấm FAIL (exception)
        error = f"{type(e).__name__}: {e}"

    traj = env.trajectory()
    traj["end_reason"] = traj["end_reason"] or ("error" if error else "no_tool_call")
    traj.update(error=error, messages=messages, nudges=nudges,
                latency_s=round(time.perf_counter() - t0, 2))
    return traj
