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
    POST /api/subjects                       -> process temporary EDF uploads
    POST /api/subjects/metrics               -> save locally computed metrics
    PUT /api/subjects/<name>                 -> update info or process temporary EDFs
    PUT /api/subjects/<name>/metrics         -> update with locally computed metrics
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
from http.cookies import CookieError, SimpleCookie
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote

from config import load_config
from backend import EEGBackend
from auth import admin_credentials_configured, verify_admin_credentials
from database import SubjectConflictError
from edf_processor import compute_subject_metrics

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

# One shared backend instance (loads the workbooks once at startup).
BACKEND = EEGBackend(load_config())
MAX_REQUEST_BYTES = 10_000_000
MAX_EDF_UPLOAD_BYTES = 1_000_000_000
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

    def _read_json(self, max_bytes=MAX_REQUEST_BYTES):
        length = int(self.headers.get("Content-Length", "0"))
        if length > max_bytes:
            raise ValueError("Request exceeds the upload size limit.")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _read_edf_upload(self, temporary_directory):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid upload size.") from exc
        if length <= 0 or length > MAX_EDF_UPLOAD_BYTES:
            raise ValueError("Missing or oversized EDF upload.")

        content_type = self.headers.get("Content-Type", "")
        if content_type.split(";", 1)[0].strip().casefold() != "multipart/form-data":
            raise ValueError("Expected multipart subject information and EDF files.")
        headers = (
            f"Content-Type: {content_type}\r\n"
            "MIME-Version: 1.0\r\n\r\n"
        ).encode("ascii")
        body = self.rfile.read(length)
        if len(body) != length:
            raise ValueError("The EDF upload was incomplete.")
        message = BytesParser(policy=policy.default).parsebytes(headers + body)
        if not message.is_multipart():
            raise ValueError("Expected multipart subject information and EDF files.")

        info = None
        replace = False
        edf_paths = []
        seen_fields = set()
        for part in message.iter_parts():
            if part.get_content_disposition() != "form-data":
                continue
            field_name = part.get_param(
                "name", header="content-disposition"
            )
            filename = part.get_filename()
            if field_name == "edf_files":
                if not filename:
                    continue
                if os.path.splitext(filename)[1].casefold() != ".edf":
                    raise ValueError(f"{filename} is not an EDF file.")
                payload = part.get_payload(decode=True) or b""
                path = os.path.join(
                    temporary_directory, f"{len(edf_paths) + 1:03d}.edf"
                )
                with open(path, "wb") as recording:
                    recording.write(payload)
                edf_paths.append(path)
                continue

            if filename:
                raise ValueError("Unexpected uploaded file field.")
            if field_name not in {"info", "replace"} or field_name in seen_fields:
                raise ValueError("Unexpected or duplicate subject upload field.")
            seen_fields.add(field_name)
            value = (part.get_payload(decode=True) or b"").decode("utf-8")
            if field_name == "info":
                info = json.loads(value)
                if not isinstance(info, dict):
                    raise ValueError("Expected subject information.")
            elif value.casefold() in {"true", "false"}:
                replace = value.casefold() == "true"
            else:
                raise ValueError("The replace option must be a boolean.")

        if info is None:
            raise ValueError("Expected subject information.")
        if not edf_paths:
            raise ValueError("Upload at least one EDF recording.")
        return info, replace, edf_paths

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

        operation_id = self._operation_progress_id()
        try:
            if not self._authorize_mutation():
                return
            if path == "/api/subjects":
                _set_operation_progress(operation_id, "Receiving EDF files")
                with tempfile.TemporaryDirectory(prefix="eegviz-edf-") as temporary_directory:
                    info, replace, edf_paths = self._read_edf_upload(
                        temporary_directory
                    )
                    BACKEND.validate_subject_creation(info, replace=replace)
                    metrics = compute_subject_metrics(
                        edf_paths,
                        lambda message: _set_operation_progress(
                            operation_id, message
                        ),
                    )
                    result = BACKEND.create_subject_from_metrics(
                        info,
                        metrics,
                        replace=replace,
                        progress_callback=lambda message: _set_operation_progress(
                            operation_id, message
                        ),
                    )
                self._send_json(result)
                return
            if path != "/api/subjects/metrics":
                self.send_error(404, "Not found")
                return
            payload = self._read_json(max_bytes=10_000_000)
            if not isinstance(payload, dict) or not isinstance(payload.get("info"), dict):
                raise ValueError("Expected subject information and computed metrics.")
            if set(payload) - {"info", "metrics", "replace"}:
                raise ValueError("Unexpected fields in computed subject data.")
            replace = payload.get("replace", False)
            if not isinstance(replace, bool):
                raise ValueError("The replace option must be a boolean.")
            _set_operation_progress(operation_id, "Saving locally computed metrics")
            result = BACKEND.create_subject_from_metrics(
                payload["info"],
                payload.get("metrics"),
                replace=replace,
                progress_callback=lambda message: _set_operation_progress(
                    operation_id, message
                ),
            )
            self._send_json(result)
        except Exception as exc:
            self._send_api_error(exc)
        finally:
            _finish_operation_progress(operation_id)

    def do_PUT(self):
        operation_id = self._operation_progress_id()
        try:
            if not self._authorize_mutation():
                return
            _set_operation_progress(operation_id, "Receiving update data")
            parsed = urlparse(self.path)
            parts = parsed.path.strip("/").split("/")
            if parts[:2] != ["api", "subjects"]:
                self.send_error(404, "Not found")
                return
            if len(parts) == 4 and parts[3] == "metrics":
                old_name = unquote(parts[2])
                payload = self._read_json(max_bytes=10_000_000)
                if not isinstance(payload, dict) or not isinstance(payload.get("info"), dict):
                    raise ValueError("Expected subject information and computed metrics.")
                if set(payload) != {"info", "metrics"}:
                    raise ValueError("Unexpected fields in computed subject data.")
                result = BACKEND.update_subject_from_metrics(
                    old_name,
                    payload["info"],
                    payload.get("metrics"),
                    progress_callback=lambda message: _set_operation_progress(
                        operation_id, message
                    ),
                )
            elif len(parts) == 3:
                old_name = unquote(parts[2])
                content_type = self.headers.get("Content-Type", "").split(";", 1)[0]
                if content_type.strip().casefold() == "multipart/form-data":
                    _set_operation_progress(operation_id, "Receiving EDF files")
                    with tempfile.TemporaryDirectory(prefix="eegviz-edf-") as temporary_directory:
                        info, _, edf_paths = self._read_edf_upload(
                            temporary_directory
                        )
                        metrics = compute_subject_metrics(
                            edf_paths,
                            lambda message: _set_operation_progress(
                                operation_id, message
                            ),
                        )
                        result = BACKEND.update_subject_from_metrics(
                            old_name,
                            info,
                            metrics,
                            progress_callback=lambda message: _set_operation_progress(
                                operation_id, message
                            ),
                        )
                elif content_type.strip().casefold() == "application/json":
                    payload = self._read_json(max_bytes=1_000_000)
                    if not isinstance(payload, dict) or not isinstance(payload.get("info"), dict):
                        raise ValueError("Expected subject information.")
                    if set(payload) != {"info"}:
                        raise ValueError("Unexpected fields in subject information.")
                    result = BACKEND.update_subject(
                        old_name,
                        payload["info"],
                        progress_callback=lambda message: _set_operation_progress(
                            operation_id, message
                        ),
                    )
                else:
                    self._send_json(
                        {"error": "Expected JSON subject information or multipart EDF files."},
                        status=415,
                    )
                    return
            else:
                self.send_error(404, "Not found")
                return
            self._send_json(result)
        except Exception as exc:
            self._send_api_error(exc)
        finally:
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
