"""Reference web server for the EEG visualization backend.

Uses only the Python standard library (no Flask/FastAPI required) so it
runs anywhere. It exposes the EEGBackend as JSON endpoints and serves the
browser front-end in web/index.html — demonstrating that the same backend
that powers the PyQt GUI can drive a web GUI.

Run under the pyllm environment:
    python web_server.py            # serves on http://127.0.0.1:8000
    python web_server.py 8080       # custom port

Endpoints:
    GET /api/options                         -> subjects, metrics, bands, defaults
    GET /api/layout                          -> head geometry + electrode positions
    GET /api/progress/<id>                   -> current subject-operation status
    GET /api/connectivity?subject=&metric=&band=
    GET /api/compare?a=&b=&metric=&band=     -> two-patient side-by-side payload
    GET /api/coherence_line?pre=&post=&band=&control=
    POST /api/subjects                       -> upload EDFs and create/replace a subject
    PUT /api/subjects/<name>                 -> recalculate and update a subject
    DELETE /api/subjects/<name>              -> permanently remove a subject

Subject-management requests require an admin session.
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
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote

from config import load_config
from backend import EEGBackend
from auth import admin_credentials_configured, verify_admin_credentials
from database import SubjectConflictError

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

# One shared backend instance (loads the workbooks once at startup).
BACKEND = EEGBackend(load_config())
MAX_REQUEST_BYTES = 1_000_000_000
SESSION_COOKIE = "eeg_admin_session"
SESSION_MAX_AGE = 8 * 60 * 60
SESSIONS = {}
SESSIONS_LOCK = threading.Lock()
OPERATION_PROGRESS = {}
OPERATION_PROGRESS_LOCK = threading.Lock()
PROGRESS_RETENTION_SECONDS = 300


def _set_operation_progress(operation_id, message, complete=False):
    if not operation_id:
        return
    now = time.monotonic()
    with OPERATION_PROGRESS_LOCK:
        expired = [
            key for key, state in OPERATION_PROGRESS.items()
            if state["complete"] and now - state["updated"] > PROGRESS_RETENTION_SECONDS
        ]
        for key in expired:
            del OPERATION_PROGRESS[key]
        OPERATION_PROGRESS[operation_id] = {
            "message": message,
            "complete": complete,
            "updated": now,
        }


def _finish_operation_progress(operation_id):
    if not operation_id:
        return
    with OPERATION_PROGRESS_LOCK:
        state = OPERATION_PROGRESS.get(operation_id)
        if state is None:
            OPERATION_PROGRESS[operation_id] = {
                "message": "Operation finished",
                "complete": True,
                "updated": time.monotonic(),
            }
        else:
            state["complete"] = True
            state["updated"] = time.monotonic()


def _get_operation_progress(operation_id):
    with OPERATION_PROGRESS_LOCK:
        state = OPERATION_PROGRESS.get(operation_id)
        if state is None:
            return {
                "message": "Preparing the metric calculation",
                "complete": False,
            }
        return {
            "message": state["message"],
            "complete": state["complete"],
        }


class Handler(BaseHTTPRequestHandler):

    def _send_json(self, payload, status=200, headers=None):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length > MAX_REQUEST_BYTES:
            raise ValueError("Request exceeds the upload size limit.")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _read_multipart(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("Missing or oversized upload request.")
        content_type = self.headers.get("Content-Type", "")
        headers = (
            f"Content-Type: {content_type}\r\n"
            "MIME-Version: 1.0\r\n\r\n"
        ).encode("ascii")
        message = BytesParser(policy=policy.default).parsebytes(
            headers + self.rfile.read(length)
        )
        if not message.is_multipart():
            raise ValueError("Expected multipart form data.")

        fields = {}
        files = []
        try:
            for part in message.iter_parts():
                disposition = part.get_content_disposition()
                name = part.get_param("name", header="content-disposition")
                if disposition != "form-data" or not name:
                    continue
                payload = part.get_payload(decode=True) or b""
                filename = part.get_filename()
                if filename:
                    if os.path.splitext(filename)[1].casefold() != ".edf":
                        raise ValueError(f"{filename} is not an EDF file.")
                    handle = tempfile.NamedTemporaryFile(delete=False, suffix=".edf")
                    try:
                        handle.write(payload)
                    finally:
                        handle.close()
                    files.append((handle.name, os.path.basename(filename)))
                else:
                    fields.setdefault(name, []).append(
                        payload.decode(part.get_content_charset() or "utf-8").strip()
                    )
        except Exception:
            for path, _ in files:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
            raise
        return fields, files

    def _check_mutation_origin(self):
        host_header = self.headers.get("Host", "").casefold()
        origin = self.headers.get("Origin")
        parsed_origin = urlparse(origin or "")
        if (
            not host_header
            or parsed_origin.scheme.casefold() not in ("http", "https")
            or parsed_origin.netloc.casefold() != host_header
        ):
            raise PermissionError("Subject changes require a same-origin request.")

    def _session_token(self):
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
        except CookieError:
            return None
        session_cookie = cookie.get(SESSION_COOKIE)
        return session_cookie.value if session_cookie else None

    def _has_admin_session(self):
        token = self._session_token()
        if token is None:
            return False
        now = time.time()
        with SESSIONS_LOCK:
            expires_at = SESSIONS.get(token)
            if expires_at is None:
                return False
            if expires_at <= now:
                del SESSIONS[token]
                return False
        return True

    def _operation_progress_id(self):
        operation_id = self.headers.get("X-Progress-ID", "")
        if (
            not operation_id
            or len(operation_id) > 64
            or any(not (character.isalnum() or character == "-") for character in operation_id)
        ):
            return None
        return operation_id

    def _logout_admin(self):
        token = self._session_token()
        if token:
            with SESSIONS_LOCK:
                SESSIONS.pop(token, None)
        cookie = f"{SESSION_COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict"
        if urlparse(self.headers.get("Origin", "")).scheme.casefold() == "https":
            cookie += "; Secure"
        self._send_json(
            {"authenticated": False},
            headers={"Set-Cookie": cookie},
        )

    def _authorize_mutation(self):
        self._check_mutation_origin()
        if not admin_credentials_configured():
            self._send_json(
                {"error": "Admin authentication is not configured."},
                status=503,
            )
            return False
        if not self._has_admin_session():
            self._send_json(
                {"error": "Admin login is required for subject changes."},
                status=401,
            )
            return False
        return True

    def _handle_admin_login(self):
        self._check_mutation_origin()
        if not admin_credentials_configured():
            self._send_json(
                {"error": "Set ADMIN_USERNAME and ADMIN_PASSWORD to enable admin access."},
                status=503,
            )
            return
        credentials = self._read_json()
        if not isinstance(credentials, dict):
            raise ValueError("Expected username and password.")
        if not verify_admin_credentials(
            credentials.get("username", ""),
            credentials.get("password", ""),
        ):
            self._send_json({"error": "Invalid username or password."}, status=401)
            return

        token = secrets.token_urlsafe(32)
        with SESSIONS_LOCK:
            SESSIONS[token] = time.time() + SESSION_MAX_AGE
        origin_is_secure = (
            urlparse(self.headers.get("Origin", "")).scheme.casefold() == "https"
        )
        cookie = (
            f"{SESSION_COOKIE}={token}; Path=/; Max-Age={SESSION_MAX_AGE}; "
            "HttpOnly; SameSite=Strict"
        )
        if origin_is_secure:
            cookie += "; Secure"
        self._send_json(
            {"authenticated": True},
            headers={"Set-Cookie": cookie},
        )

    def _send_api_error(self, exc):
        if isinstance(exc, SubjectConflictError):
            status = 409
        elif isinstance(exc, PermissionError):
            status = 403
        elif isinstance(exc, KeyError):
            status = 404
        elif isinstance(exc, (ValueError, json.JSONDecodeError)):
            status = 400
        else:
            status = 500
            traceback.print_exc()
        self._send_json({"error": str(exc)}, status=status)

    def _send_file(self, path, content_type):
        try:
            with open(path, "rb") as f:
                body = f.read()
        except OSError:
            self.send_error(404, "Not found")
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        def arg(name, default=None):
            values = query.get(name)
            return values[0] if values else default

        try:
            if path == "/" or path == "/index.html":
                self._send_file(os.path.join(WEB_DIR, "index.html"), "text/html")

            elif path == "/api/auth/status":
                self._send_json({
                    "configured": admin_credentials_configured(),
                    "authenticated": self._has_admin_session(),
                })

            elif path.startswith("/api/progress/"):
                if not self._has_admin_session():
                    self._send_json(
                        {"error": "Admin login is required to view progress."},
                        status=401,
                    )
                else:
                    operation_id = path[len("/api/progress/"):]
                    self._send_json(_get_operation_progress(operation_id))

            elif path == "/api/options":
                self._send_json(BACKEND.options())

            elif path == "/api/layout":
                self._send_json(BACKEND.head_layout())

            elif path == "/api/connectivity":
                self._send_json(BACKEND.connectivity(
                    arg("subject"), arg("metric"), arg("band")
                ))

            elif path == "/api/compare":
                self._send_json(BACKEND.compare(
                    arg("a"), arg("b"), arg("metric"), arg("band")
                ))
                
            elif path == "/api/difference":
                self._send_json(BACKEND.difference(
                    arg("a"), arg("b"), arg("metric"), arg("band")
                ))

            elif path == "/api/coherence_line":
                params = parse_qs(parsed.query)
                pre = params["pre"][0]
                post = params["post"][0]
                control = params["control"][0]
                metric = params["metric"][0]
                band = params.get("band", [None])[0]

                if metric == "Aperiodic":
                    result = BACKEND.aperiodic_line_plot(
                        pre,
                        post,
                        control
                    )
                else:
                    result = BACKEND.coherence_line_plot(
                        pre,
                        post,
                        metric,
                        band,
                        control
                    )
                self._send_json(result)

            else:
                self.send_error(404, "Not found")

        except Exception as exc:
            self._send_api_error(exc)

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/auth/login":
            try:
                self._handle_admin_login()
            except Exception as exc:
                self._send_api_error(exc)
            return
        if path == "/api/auth/logout":
            try:
                self._check_mutation_origin()
                self._logout_admin()
            except Exception as exc:
                self._send_api_error(exc)
            return

        temporary_files = []
        operation_id = self._operation_progress_id()
        try:
            if not self._authorize_mutation():
                return
            _set_operation_progress(operation_id, "Receiving uploaded EDF files")
            if path != "/api/subjects":
                self.send_error(404, "Not found")
                return
            fields, files = self._read_multipart()
            temporary_files = [path for path, _ in files]
            diagnoses = fields.get("dx", [])
            info = {
                "subject": fields.get("subject", [""])[0],
                "dx": diagnoses,
                "other_dx": fields.get("other_dx", [""])[0],
                "age": fields.get("age", [""])[0],
                "gender": fields.get("gender", [""])[0],
                "meds": fields.get("meds", [""])[0],
            }
            if not files:
                raise ValueError("Upload at least one EDF recording.")
            result = BACKEND.create_subject(
                info,
                [path for path, _ in files],
                [name for _, name in files],
                replace=fields.get("replace", ["false"])[0].casefold() == "true",
                progress_callback=lambda message: _set_operation_progress(
                    operation_id, message
                ),
            )
            self._send_json(result)
        except Exception as exc:
            self._send_api_error(exc)
        finally:
            for path in temporary_files:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
            _finish_operation_progress(operation_id)

    def do_PUT(self):
        temporary_files = []
        operation_id = self._operation_progress_id()
        try:
            if not self._authorize_mutation():
                return
            _set_operation_progress(operation_id, "Receiving update data")
            parsed = urlparse(self.path)
            parts = parsed.path.strip("/").split("/")
            if len(parts) != 3 or parts[:2] != ["api", "subjects"]:
                self.send_error(404, "Not found")
                return
            old_name = unquote(parts[2])
            fields, files = self._read_multipart()
            temporary_files = [path for path, _ in files]
            info = {
                "subject": fields.get("subject", [""])[0],
                "dx": fields.get("dx", []),
                "other_dx": fields.get("other_dx", [""])[0],
                "age": fields.get("age", [""])[0],
                "gender": fields.get("gender", [""])[0],
                "meds": fields.get("meds", [""])[0],
            }
            result = BACKEND.update_subject(
                old_name,
                info,
                [path for path, _ in files] if files else None,
                [name for _, name in files] if files else None,
                progress_callback=lambda message: _set_operation_progress(
                    operation_id, message
                ),
            )
            self._send_json(result)
        except Exception as exc:
            self._send_api_error(exc)
        finally:
            for path in temporary_files:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
            _finish_operation_progress(operation_id)

    def do_DELETE(self):
        try:
            if not self._authorize_mutation():
                return
            parsed = urlparse(self.path)
            parts = parsed.path.strip("/").split("/")
            if len(parts) != 3 or parts[:2] != ["api", "subjects"]:
                self.send_error(404, "Not found")
                return
            result = BACKEND.delete_subject(unquote(parts[2]))
            self._send_json(result)
        except Exception as exc:
            self._send_api_error(exc)

    def log_message(self, fmt, *args):
        if self.path.startswith("/api/progress/"):
            return
        # Quieter logging: one concise line per request.
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


def main():
    port = int(os.environ.get("PORT", 8000))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    server = ThreadingHTTPServer((host, port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
