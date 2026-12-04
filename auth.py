"""Environment-backed admin credential verification."""

import hmac
import os


def admin_credentials_configured():
    return bool(os.environ.get("ADMIN_USERNAME") and os.environ.get("ADMIN_PASSWORD"))


def verify_admin_credentials(username, password):
    configured_username = os.environ.get("ADMIN_USERNAME")
    configured_password = os.environ.get("ADMIN_PASSWORD")
    if not configured_username or not configured_password:
        return False
    username_matches = hmac.compare_digest(
        configured_username.encode("utf-8"),
        str(username).encode("utf-8"),
    )
    password_matches = hmac.compare_digest(
        configured_password.encode("utf-8"),
        str(password).encode("utf-8"),
    )
    return username_matches and password_matches
