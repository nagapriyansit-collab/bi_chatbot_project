"""Native Vercel Python serverless function for /api/health."""

from http.server import BaseHTTPRequestHandler
import json
import os


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        payload = {
            "status": "ok",
            "groq_configured": bool(api_key),
        }
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
