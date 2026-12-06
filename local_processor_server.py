"""Loopback-only EDF processor for browser uploads.

Run with ``python local_processor_server.py``. The startup token is required
by the web UI and is not sent to the Render server.
"""

import json
import os
import secrets
import sys
import tempfile
import threading
import time
import traceback
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from edf_processor import compute_subject_metrics


HOST = "127.0.0.1"
PORT = int(os.environ.get("EEGVIZ_LOCAL_PROCESSOR_PORT", "8765"))
MAX_REQUEST_BYTES = 1_000_000_000
TOKEN = os.environ.get("EEGVIZ_LOCAL_PROCESSOR_TOKEN") or secrets.token_urlsafe(32)
PROGRESS = {}
PROGRESS_LOCK = threading.Lock()
PROGRESS_RETENTION_SECONDS = 300


def _allowed_origins():
    configured = os.environ.get("EEGVIZ_ALLOWED_ORIGINS")
    if configured:
        return {origin.strip().rstrip("/") for origin in configured.split(",") if origin.strip()}
    return None


ALLOWED_ORIGINS = _allowed_origins()


def _origin_is_allowed(origin):
    parsed = urlparse(origin or "")
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    if ALLOWED_ORIGINS is not None:
        return origin.rstrip("/") in ALLOWED_ORIGINS
    if parsed.scheme == "http" and parsed.hostname.casefold() in {
        "localhost", "127.0.0.1", "::1"
    }:
        return True
    return (
        parsed.scheme == "https"
        and parsed.hostname.casefold().endswith(".onrender.com")
    )


def _set_progress(operation_id, message, complete=False):
    if not operation_id:
        return
    now = time.monotonic()
    with PROGRESS_LOCK:
        expired = [
            key for key, state in PROGRESS.items()
            if state["complete"] and now - state["updated"] > PROGRESS_RETENTION_SECONDS
        ]
        for key in expired:
            del PROGRESS[key]
        PROGRESS[operation_id] = {
            "message": message,
            "complete": complete,
            "updated": now,
        }


def _finish_progress(operation_id):
    if not operation_id:
        return
    with PROGRESS_LOCK:
        state = PROGRESS.get(operation_id)
        if state is None:
            PROGRESS[operation_id] = {
                "message": "Processing finished",
                "complete": True,
                "updated": time.monotonic(),
            }
        else:
            state["complete"] = True
            state["updated"] = time.monotonic()


def _get_progress(operation_id):
    with PROGRESS_LOCK:
        state = PROGRESS.get(operation_id)
        if state is None:
            return {"message": "Preparing local processing", "complete": False}
        return {"message": state["message"], "complete": state["complete"]}


class LocalProcessorHandler(BaseHTTPRequestHandler):

    def _cors_headers(self):
        origin = self.headers.get("Origin", "")
        if not _origin_is_allowed(origin):
            return {}
        return {
            "Access-Control-Allow-Origin": origin,
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Authorization, Content-Type, X-Progress-ID",
            "Access-Control-Allow-Private-Network": "true",
            "Access-Control-Max-Age": "600",
            "Vary": "Origin",
        }

    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in self._cors_headers().items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self):
        origin = self.headers.get("Origin", "")
        authorization = self.headers.get("Authorization", "")
        token = authorization[len("Bearer "):].strip() if authorization.startswith(
            "Bearer "
        ) else ""
        if not _origin_is_allowed(origin) or not secrets.compare_digest(
            token.encode("utf-8"), TOKEN.encode("utf-8")
        ):
            self._send_json({"error": "Local processor authorization failed."}, status=403)
            return False
        return True

    def _operation_id(self):
        value = self.headers.get("X-Progress-ID", "")
        if (
            not value
            or len(value) > 64
            or any(not (character.isalnum() or character == "-") for character in value)
        ):
            return None
        return value

    def _read_edfs(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("Missing or oversized EDF upload.")
        content_type = self.headers.get("Content-Type", "")
        headers = (
            f"Content-Type: {content_type}\r\n"
            "MIME-Version: 1.0\r\n\r\n"
        ).encode("ascii")
        message = BytesParser(policy=policy.default).parsebytes(
            headers + self.rfile.read(length)
        )
        if not message.is_multipart():
            raise ValueError("Expected multipart EDF files.")

        paths = []
        try:
            for part in message.iter_parts():
                if part.get_content_disposition() != "form-data":
                    continue
                filename = part.get_filename()
                if not filename:
                    continue
                if os.path.splitext(filename)[1].casefold() != ".edf":
                    raise ValueError(f"{filename} is not an EDF file.")
                handle = tempfile.NamedTemporaryFile(delete=False, suffix=".edf")
                try:
                    handle.write(part.get_payload(decode=True) or b"")
                finally:
                    handle.close()
                paths.append(handle.name)
        except Exception:
            for path in paths:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
            raise
        if not paths:
            raise ValueError("Upload at least one EDF recording.")
        return paths

    def do_OPTIONS(self):
        headers = self._cors_headers()
        if not headers:
            self.send_error(403, "Origin is not allowed.")
            return
        self.send_response(204)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if not self._authorized():
            return
        path = urlparse(self.path).path
        if path == "/api/status":
            self._send_json({"ready": True})
        elif path.startswith("/api/progress/"):
            self._send_json(_get_progress(path[len("/api/progress/"):]))
        else:
            self._send_json({"error": "Not found."}, status=404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/compute":
            self._send_json({"error": "Not found."}, status=404)
            return
        if not self._authorized():
            return

        operation_id = self._operation_id()
        paths = []
        _set_progress(operation_id, "Receiving EDF files on this machine")
        try:
            paths = self._read_edfs()
            metrics = compute_subject_metrics(
                paths,
                lambda message: _set_progress(operation_id, message),
            )
            self._send_json({"metrics": metrics})
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception:
            traceback.print_exc()
            self._send_json(
                {"error": "Local processing failed. Check the processor terminal."},
                status=500,
            )
        finally:
            for path in paths:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
            _finish_progress(operation_id)

    def log_message(self, fmt, *args):
        if self.path.startswith("/api/progress/"):
            return
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


def main():
    server = ThreadingHTTPServer((HOST, PORT), LocalProcessorHandler)
    print(f"Local EDF processor listening at http://{HOST}:{PORT}")
    print(f"Copy this token into the web app's Local Processor settings: {TOKEN}")
    if ALLOWED_ORIGINS is not None:
        print("Allowed web origins: " + ", ".join(sorted(ALLOWED_ORIGINS)))
    else:
        print(
            "Allowed web origins: localhost and HTTPS *.onrender.com "
            "(set EEGVIZ_ALLOWED_ORIGINS for a custom domain)"
        )
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local EDF processor.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
