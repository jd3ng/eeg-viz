import http.client
import json
import os
import threading
import time
import unittest
from unittest.mock import patch
from http.server import ThreadingHTTPServer

from local_processor_server import LocalProcessorHandler


class LocalProcessorServerTests(unittest.TestCase):

    def setUp(self):
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), LocalProcessorHandler
        )
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.host, self.port = self.server.server_address

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(self, method, path, headers=None, body=None):
        connection = http.client.HTTPConnection(self.host, self.port, timeout=5)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        response_body = response.read()
        response_headers = dict(response.getheaders())
        connection.close()
        return response.status, response_headers, response_body

    def test_processing_requires_local_token(self):
        status, headers, body = self._request(
            "GET",
            "/api/status",
            {"Origin": "https://eeg-viz.onrender.com"},
        )
        self.assertEqual(status, 403)
        self.assertIn(b"authorization failed", body.lower())
        self.assertEqual(
            headers["Access-Control-Allow-Origin"],
            "https://eeg-viz.onrender.com",
        )

    def test_local_processing_returns_metrics_and_deletes_temporary_edfs(self):
        boundary = "local-processor-test-boundary"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="edf_files"; filename="sample.edf"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode("ascii") + b"not-real-edf\r\n" + (
            f"--{boundary}--\r\n"
        ).encode("ascii")
        observed_paths = []

        def fake_compute(paths, progress_callback):
            observed_paths.extend(paths)
            self.assertTrue(os.path.isfile(paths[0]))
            progress_callback("Calculating test metrics")
            return {"Coherence": {"Alpha": {"F3-F4": 0.5}}}

        headers = {
            "Origin": "https://eeg-viz.onrender.com",
            "Authorization": "Bearer test-token",
            "X-Progress-ID": "test-operation",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        }
        with patch("local_processor_server.TOKEN", "test-token"), patch(
            "local_processor_server.compute_subject_metrics",
            side_effect=fake_compute,
        ):
            status, response_headers, response_body = self._request(
                "POST", "/api/compute", headers, body
            )
            result = json.loads(response_body)
            progress_status, _, progress_body = self._request(
                "GET",
                "/api/progress/test-operation",
                {
                    "Origin": "https://eeg-viz.onrender.com",
                    "Authorization": "Bearer test-token",
                },
            )

        self.assertEqual(status, 200)
        self.assertEqual(progress_status, 200)
        self.assertEqual(
            result["metrics"],
            {"Coherence": {"Alpha": {"F3-F4": 0.5}}},
        )
        self.assertEqual(
            response_headers["Access-Control-Allow-Origin"],
            "https://eeg-viz.onrender.com",
        )
        self.assertEqual(json.loads(progress_body)["complete"], True)
        deadline = time.monotonic() + 1
        while observed_paths and os.path.exists(observed_paths[0]) and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(os.path.exists(observed_paths[0]))

    def test_private_network_preflight_is_allowed_for_render_origin(self):
        status, headers, _ = self._request(
            "OPTIONS",
            "/api/compute",
            {
                "Origin": "https://eeg-viz.onrender.com",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        self.assertEqual(status, 204)
        self.assertEqual(headers["Access-Control-Allow-Private-Network"], "true")
        self.assertIn("Authorization", headers["Access-Control-Allow-Headers"])


if __name__ == "__main__":
    unittest.main()
