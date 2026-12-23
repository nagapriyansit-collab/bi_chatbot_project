"""Native Vercel Python serverless function for /api/chat using Groq REST API."""

from http.server import BaseHTTPRequestHandler
import json
import os
import urllib.error
import urllib.request

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_FALLBACK_MODEL = "openai/gpt-oss-20b"


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        try:
            api_key = os.environ.get("GROQ_API_KEY", "").strip()
            if not api_key:
                self._send_json(
                    400,
                    {"detail": "GROQ_API_KEY is not set in Vercel Environment Variables."},
                )
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
                data = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"detail": "Invalid JSON request body."})
                return

            question = str(data.get("question", "")).strip()
            summary = str(data.get("summary", data.get("data_summary", ""))).strip()
            if not question:
                self._send_json(400, {"detail": "Please enter a question."})
                return

            prompt = (
                "You are an accurate Business Intelligence Analyst.\n"
                "Answer the user's question using only the business data summary below.\n"
                "Do not invent values, figures, products, categories, or trends.\n\n"
                f"BUSINESS DATA SUMMARY:\n{summary or 'No business data summary provided.'}\n\n"
                f"USER QUESTION:\n{question}"
            )

            models_to_try = [GROQ_MODEL, GROQ_FALLBACK_MODEL]
            last_err = None
            for idx, target_model in enumerate(models_to_try):
                req_payload = json.dumps(
                    {
                        "model": target_model,
                        "messages": [
                            {
                                "role": "system",
                                "content": "You are a helpful, accurate Business Intelligence Analyst.",
                            },
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.2,
                        "max_tokens": 1024,
                    }
                ).encode("utf-8")

                req = urllib.request.Request(
                    GROQ_URL,
                    data=req_payload,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                        "User-Agent": "bi-chatbot-vercel/1.0",
                    },
                    method="POST",
                )

                try:
                    with urllib.request.urlopen(req, timeout=25) as resp:
                        resp_data = json.loads(resp.read().decode("utf-8"))
                        answer = (
                            resp_data.get("choices", [{}])[0]
                            .get("message", {})
                            .get("content", "")
                            .strip()
                        )
                        if not answer:
                            self._send_json(502, {"detail": "Groq returned an empty response."})
                            return
                        self._send_json(200, {"answer": answer, "model": target_model})
                        return
                except urllib.error.HTTPError as exc:
                    err_body = exc.read().decode("utf-8", errors="replace")
                    if exc.code in (404, 429) and idx == 0:
                        last_err = (exc.code, err_body)
                        continue
                    self._send_json(
                        502,
                        {"detail": f"Groq API error ({exc.code}): {err_body[:300]}"},
                    )
                    return
                except Exception as exc:
                    self._send_json(502, {"detail": f"Failed to reach Groq API: {exc}"})
                    return

            if last_err:
                self._send_json(
                    502,
                    {"detail": f"Groq API error ({last_err[0]}): {last_err[1][:300]}"},
                )
        except BaseException as exc:
            self._send_json(500, {"detail": f"{type(exc).__name__}: {exc}"})
