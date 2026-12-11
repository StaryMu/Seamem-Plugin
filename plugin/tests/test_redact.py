"""Redaction patterns and store-side enforcement (stdlib only)."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(PLUGIN_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT / 'src'))

from seamem_plugin.redact import REDACTED, redact  # noqa: E402
from seamem_plugin.store import Store  # noqa: E402

JWT = ('eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.'
       'eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIn0.'
       'dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk')
GOOGLE_KEY = 'AIza' + 'Sy' + 'x' * 33  # exactly AIza + 35 characters
AWS_SECRET = 'wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY'
BASIC = 'dXNlcjpwYXNzd29yZA=='


class RedactionPatternTests(unittest.TestCase):
    def assert_redacted(self, text: str, secret: str, expected: str) -> None:
        clean, changed = redact(text)
        self.assertTrue(changed)
        self.assertNotIn(secret, clean)
        self.assertEqual(clean, expected)

    def test_google_key_fixture_has_the_documented_length(self) -> None:
        self.assertEqual(len(GOOGLE_KEY), 39)

    def test_jwt_is_redacted(self) -> None:
        self.assert_redacted(f'auth {JWT} end', JWT, f'auth {REDACTED} end')

    def test_google_api_key_is_redacted(self) -> None:
        self.assert_redacted(f'key={GOOGLE_KEY} done', GOOGLE_KEY, f'key={REDACTED} done')

    def test_aws_secret_access_key_is_redacted(self) -> None:
        self.assert_redacted(f'aws_secret_access_key = {AWS_SECRET}',
                             AWS_SECRET, f'aws_secret_access_key = {REDACTED}')
        self.assert_redacted(f'"aws_secret_access_key": "{AWS_SECRET}"',
                             AWS_SECRET, f'"aws_secret_access_key": "{REDACTED}"')
        self.assert_redacted(f"{{'aws_secret_access_key': '{AWS_SECRET}'}}",
                             AWS_SECRET, f"{{'aws_secret_access_key': '{REDACTED}'}}")

    def test_basic_auth_header_is_redacted(self) -> None:
        self.assert_redacted(f'Authorization: Basic {BASIC}',
                             BASIC, f'Authorization: Basic {REDACTED}')

    def test_url_credentials_are_redacted(self) -> None:
        self.assert_redacted('postgres://admin:s3cr3t@db.internal:5432/app',
                             'admin:s3cr3t',
                             f'postgres://{REDACTED}@db.internal:5432/app')
        self.assert_redacted('see https://token:hunter2@example.com/x now',
                             'token:hunter2',
                             f'see https://{REDACTED}@example.com/x now')

    def test_bearer_and_env_regressions(self) -> None:
        self.assert_redacted('Authorization: Bearer abcdefgh12345678',
                             'abcdefgh12345678', f'Authorization: Bearer {REDACTED}')
        self.assert_redacted('GITHUB_TOKEN=ghp_' + 'b' * 24,
                             'ghp_' + 'b' * 24, f'GITHUB_TOKEN={REDACTED}')

    def test_clean_text_and_empty_input_are_unchanged(self) -> None:
        text = 'the plain answer is 42'
        self.assertEqual(redact(text), (text, False))
        self.assertEqual(redact(''), ('', False))

    def test_redaction_is_stable(self) -> None:
        clean, changed = redact(f'token: bearer-value {JWT}')
        self.assertTrue(changed)
        self.assertEqual(redact(clean), (clean, False))


class StoreRedactionTests(unittest.TestCase):
    def test_remember_redacts_before_insert_and_dedupe(self) -> None:
        secret = 'sk-' + 'c' * 24
        with tempfile.TemporaryDirectory() as temporary:
            with Store(Path(temporary) / 'index.sqlite') as store:
                first = store.remember(f'deploy with {secret}')
                second = store.remember(f'deploy with {secret}')
                rows = store.memories()
        self.assertEqual(first, second)
        self.assertEqual(len(rows), 1)
        self.assertNotIn(secret, rows[0]['text'])
        self.assertIn(REDACTED, rows[0]['text'])
        self.assertEqual(rows[0]['sha256'],
                         hashlib.sha256(rows[0]['text'].encode('utf-8')).hexdigest())


if __name__ == '__main__':
    unittest.main()
