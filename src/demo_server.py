import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from schema import MISSING_CONTROL
from toolbox_talk import make_talk
from warning_tool import build_warning, load_resources

PAGE = Path(__file__).with_name("demo_page.html")
MAX_QUERY_CHARS = 500
DEVANAGARI = re.compile(r"[\u0900-\u097F]")
UNSUPPORTED_SCRIPT = (
    "This demo searches the English OSHA reports with an English-only model, so it cannot read Hindi or Marathi text. "
    "Please describe the task in English. A separate Hindi and Marathi search test is described in the README (Task 5)."
)
LOCK = threading.Lock()
STATE = {}


def make_response(payload):
    query = str(payload.get("query", "")).strip()
    if not query:
        return {"error": "Please type a planned task."}
    if len(query) > MAX_QUERY_CHARS:
        return {"error": f"Please keep the description under {MAX_QUERY_CHARS} characters."}
    if DEVANAGARI.search(query):
        return {"error": UNSUPPORTED_SCRIPT}
    retriever = STATE["retriever"]
    mode = payload.get("mode", "hybrid")
    if mode not in retriever.available_modes():
        mode = "hybrid"
    with LOCK:
        w = build_warning(query, retriever, STATE["corpus"], STATE["ext"], mode=mode, k=3)
    for item in w.get("items", []):
        if item["missing_control"]:
            item["missing_control_meaning"] = MISSING_CONTROL[item["missing_control"]]
    if w.get("status") == "ok":
        w["toolbox_talk"] = make_talk(w)
    return w


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, content_type):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/health":
            self._send(200, json.dumps({"status": "ok", "dense": STATE["retriever"].has_dense}), "application/json")
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/warn":
            self._send(404, "not found", "text/plain")
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._send(400, json.dumps({"error": "Invalid request."}), "application/json")
            return
        self._send(200, json.dumps(make_response(payload), default=str), "application/json")

    def log_message(self, fmt, *args):
        print("[request]", fmt % args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/all_clean.csv")
    parser.add_argument("--extractions", default="results/llm_extractions.csv")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-dense", action="store_true")
    args = parser.parse_args()

    print("loading reports and search index...")
    retriever, corpus, ext = load_resources(args.data, args.extractions, use_dense=not args.no_dense)
    if not retriever.has_dense and not args.no_dense:
        print(f"note: {retriever.dense_error}; using keyword search only")
    STATE.update(retriever=retriever, corpus=corpus, ext=ext)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"ready: open http://127.0.0.1:{args.port} in your browser (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()