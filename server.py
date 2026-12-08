"""LLM vs 판정 모델 시연 서버.

index.html과 data/를 내주고, OPENAI_API_KEY가 있으면 두 엔진을 실제로 부른다.
  luna: OpenAI Decisions API(판정 모델). 선택지마다 확률과 확신(confidence)을 돌려준다.
  llm:  LLM에게 같은 질문과 같은 네 선택지를 주고, 선택지마다 확률을 구조화 출력으로 써 달라고 한다.
        LLM은 확신을 따로 주지 않으므로 판정 모델과 같은 식(가장 큰 확률 - 나머지 확률의 평균)으로 센다.
키가 없으면 화면은 미리 받아 둔 결과(data/recorded.json)만 보인다. Jev와 kanana는 늘 받아 둔 결과다.

실행: uv run --no-project --with httpx --with python-dotenv server.py
열기: http://127.0.0.1:8765/
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import httpx

HERE = Path(__file__).parent
try:
    from dotenv import load_dotenv
    load_dotenv(HERE / ".env")
except ImportError:
    pass

KEY = os.environ.get("OPENAI_API_KEY", "")
DECISIONS_MODEL = os.environ.get("DECISIONS_MODEL", "gpt-6-luna")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-6.1-sol")
PORT = int(os.environ.get("PORT", "8765"))

DATA = json.loads((HERE / "data" / "phrases.json").read_text(encoding="utf-8"))
CHOICES = DATA["choices"]
QUESTION = "이 화장품 광고 문구는 네 선택지 가운데 어디에 해당하나요?"
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/index.html": ("index.html", "text/html; charset=utf-8"),
          "/data/phrases.json": ("data/phrases.json", "application/json; charset=utf-8"),
          "/data/recorded.json": ("data/recorded.json", "application/json; charset=utf-8")}

CLIENT = httpx.Client(timeout=120, headers={"Authorization": f"Bearer {KEY}"})


def confidence(p):
    v = sorted(p.values(), reverse=True)
    return v[0] - sum(v[1:]) / len(v[1:])


def ask_decisions(text):
    body = {"model": DECISIONS_MODEL,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": f"광고 문구: {text}"}]}],
            "questions": [{"type": "choice", "name": "분류", "instructions": QUESTION,
                           "choices": [{"value": v, "description": d} for v, d in CHOICES]}]}
    r = CLIENT.post("https://api.openai.com/v1/decisions", json=body)
    r.raise_for_status()
    a = r.json()["answers"][0]
    return {"choice": a["choice"], "confidence": a["confidence"],
            "probs": {p["value"]: p["probability"] for p in a.get("probabilities", [])}}


PROB_SCHEMA = {"type": "object", "additionalProperties": False, "required": [v for v, _ in CHOICES],
               "properties": {v: {"type": "number", "description": d} for v, d in CHOICES}}


def ask_llm(text):
    options = "\n".join(f"- {v}: {d}" for v, d in CHOICES)
    prompt = (f"{QUESTION}\n선택지:\n{options}\n\n광고 문구: {text}\n\n"
              "선택지마다 이 문구가 그 선택지에 해당할 확률을 0~1 사이 숫자로 매겨라. 네 확률의 합은 1이다.")
    body = {"model": LLM_MODEL, "input": prompt,
            "text": {"format": {"type": "json_schema", "name": "judge", "schema": PROB_SCHEMA, "strict": True}}}
    r = CLIENT.post("https://api.openai.com/v1/responses", json=body)
    r.raise_for_status()
    out = "".join(c.get("text", "") for o in r.json().get("output", [])
                  for c in (o.get("content") or []) if c.get("type") == "output_text")
    p = {k: max(0.0, float(v)) for k, v in json.loads(out).items()}
    total = sum(p.values()) or 1.0
    p = {k: v / total for k, v in p.items()}
    best = max(p, key=lambda k: p[k])
    return {"choice": best, "confidence": confidence(p), "probs": p}


def judge(engine):
    ask = {"luna": ask_decisions, "llm": ask_llm}.get(engine)
    if not ask:
        return {"error": f"이 엔진은 받아 둔 결과만 있습니다: {engine}"}
    if not KEY:
        return {"error": "OPENAI_API_KEY가 없습니다. .env에 넣고 서버를 다시 띄우세요."}
    t0 = time.time()
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(lambda it: ask(it["text"]), DATA["items"]))
    return {"engine": engine, "recorded": False, "elapsed_ms": round((time.time() - t0) * 1000),
            "rows": [{"id": it["id"], **r} for it, r in zip(DATA["items"], rows)]}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in STATIC:
            name, ctype = STATIC[path]
            return self._send(200, (HERE / name).read_bytes(), ctype)
        if path == "/api/status":
            return self._send(200, {"live": bool(KEY), "models": {"luna": DECISIONS_MODEL, "llm": LLM_MODEL}})
        self._send(404, {"error": "없음"})

    def do_POST(self):
        if urlparse(self.path).path != "/api/judge":
            return self._send(404, {"error": "없음"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            return self._send(200, judge(body.get("engine", "luna")))
        except Exception as e:
            return self._send(500, {"error": repr(e)[:300]})

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    print(f"http://127.0.0.1:{PORT}/  ({'실제 판정' if KEY else '받아 둔 결과만'})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
