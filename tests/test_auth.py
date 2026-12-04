import os
import unittest
from unittest.mock import patch

from auth import admin_credentials_configured, verify_admin_credentials


class AdminAuthTests(unittest.TestCase):

    def test_credentials_are_required_and_checked_exactly(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(admin_credentials_configured())
            self.assertFalse(verify_admin_credentials("admin", "secret"))

        with patch.dict(
            os.environ,
            {"ADMIN_USERNAME": "test-admin", "ADMIN_PASSWORD": "test-secret"},
            clear=True,
        ):
            self.assertTrue(admin_credentials_configured())
            self.assertTrue(verify_admin_credentials("test-admin", "test-secret"))
            self.assertFalse(verify_admin_credentials("wrong-admin", "test-secret"))
            self.assertFalse(verify_admin_credentials("test-admin", "wrong-secret"))


if __name__ == "__main__":
    unittest.main()
