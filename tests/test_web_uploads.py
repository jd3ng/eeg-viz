import http.client
import json
import os
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest.mock import MagicMock, patch

import web_server
from database import SubjectConflictError


class WebServerEDFUploadTests(unittest.TestCase):

    def setUp(self):
        self.backend = MagicMock()
        self.backend.create_subject_from_metrics.return_value = {
            "subjects": ["Server-1"]
        }
        self.backend.update_subject_from_metrics.return_value = {
            "subjects": ["Server-1"]
        }
        self.observed_paths = []
        self.patches = [
            patch.object(web_server, "BACKEND", self.backend),
            patch.object(web_server.Handler, "_authorize_mutation", return_value=True),
            patch.object(
                web_server,
                "compute_subject_metrics",
                side_effect=self._compute_metrics,
            ),
        ]
        for item in self.patches:
            item.start()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), web_server.Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.host, self.port = self.server.server_address

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        for item in reversed(self.patches):
            item.stop()

    def _compute_metrics(self, paths, progress_callback):
        self.observed_paths.extend(paths)
        self.assertTrue(all(os.path.isfile(path) for path in paths))
        progress_callback("Calculating test metrics")
        return {"Coherence": {"Alpha": {"F3-F4": 0.5}}}

    @staticmethod
    def _multipart_body():
        boundary = "server-edf-upload-boundary"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="info"\r\n'
            "Content-Type: application/json; charset=utf-8\r\n\r\n"
            '{"subject":"Server-1","dx":["ASD"]}\r\n'
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="replace"\r\n\r\n'
            "false\r\n"
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="edf_files"; filename="sample.edf"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8") + b"test-edf-content\r\n" + (
            f"--{boundary}--\r\n"
        ).encode("ascii")
        return boundary, body

    def _request(self, method, path):
        boundary, body = self._multipart_body()
        connection = http.client.HTTPConnection(self.host, self.port, timeout=5)
        connection.request(
            method,
            path,
            body=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "X-Progress-ID": "web-upload-test",
            },
        )
        response = connection.getresponse()
        status = response.status
        payload = json.loads(response.read())
        connection.close()
        return status, payload

    def test_create_processes_and_deletes_temporary_edf(self):
        status, payload = self._request("POST", "/api/subjects")

        self.assertEqual(status, 200)
        self.assertEqual(payload, {"subjects": ["Server-1"]})
        self.backend.validate_subject_creation.assert_called_once_with(
            {"subject": "Server-1", "dx": ["ASD"]},
            replace=False,
        )
        self.backend.create_subject_from_metrics.assert_called_once()
        self.assertEqual(len(self.observed_paths), 1)
        self.assertFalse(os.path.exists(self.observed_paths[0]))

    def test_update_deletes_temporary_edf_when_processing_fails(self):
        def fail_processing(paths, progress_callback):
            self.observed_paths.extend(paths)
            self.assertTrue(os.path.isfile(paths[0]))
            raise RuntimeError("test processing failure")

        with patch.object(
            web_server,
            "compute_subject_metrics",
            side_effect=fail_processing,
        ), patch.object(web_server.traceback, "print_exc"):
            status, payload = self._request("PUT", "/api/subjects/Server-1")

        self.assertEqual(status, 500)
        self.assertEqual(payload["error"], "test processing failure")
        self.assertEqual(len(self.observed_paths), 1)
        self.assertFalse(os.path.exists(self.observed_paths[0]))
        self.backend.update_subject_from_metrics.assert_not_called()

    def test_create_name_conflict_is_checked_before_processing(self):
        self.backend.validate_subject_creation.side_effect = SubjectConflictError(
            "Server-1"
        )
        original_read_upload = web_server.Handler._read_edf_upload

        def capture_uploaded_paths(handler, temporary_directory):
            result = original_read_upload(handler, temporary_directory)
            self.observed_paths.extend(result[2])
            return result

        with patch.object(
            web_server.Handler,
            "_read_edf_upload",
            capture_uploaded_paths,
        ):
            status, payload = self._request("POST", "/api/subjects")

        self.assertEqual(status, 409)
        self.assertEqual(payload["error"], "Server-1")
        self.assertEqual(len(self.observed_paths), 1)
        self.assertFalse(os.path.exists(self.observed_paths[0]))
        self.backend.create_subject_from_metrics.assert_not_called()


if __name__ == "__main__":
    unittest.main()
