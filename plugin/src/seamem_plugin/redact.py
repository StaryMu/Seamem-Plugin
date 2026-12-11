"""Secret redaction for transcript text.

The transcript is durable evidence, so credentials must never reach the store
or a recall packet.  ``redact`` replaces secret *values* while keeping the
surrounding key name (``api_key: <redacted>``), and reports whether anything
actually changed so callers can set ``Record.redacted``.

Covered shapes: private-key blocks, well-known token prefixes (OpenAI, GitHub,
Slack, AWS access-key ids), Google API keys, three-part JWTs, ``Bearer`` and
``Authorization: Basic`` header values, credentials embedded in URLs
(``scheme://user:pass@host``), ``aws_secret_access_key`` assignments, generic
``key: value`` assignments and ``.env`` style lines.

Boundaries that are deliberately not perfect:

* only newline-terminated text is considered; an unterminated private-key
  block is redacted from ``BEGIN`` to the end of the input (fail closed);
* an assignment whose value contains unquoted spaces is redacted only up to
  the first whitespace, because the value grammar is intentionally simple;
* ``.env`` style ``KEY=value`` lines are redacted for any all-caps key, as the
  contract requests, even when the value is benign.
"""
from __future__ import annotations

import re
from typing import Match

REDACTED = '<redacted>'

# --- patterns --------------------------------------------------------------

_PRIVATE_KEY = re.compile(
    r'-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----'
    r'(?:.*?-----END [A-Z0-9 ]*PRIVATE KEY-----|.*\Z)',
    re.DOTALL,
)

_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ('openai', re.compile(r'sk-[A-Za-z0-9_-]{20,}')),
    ('github', re.compile(r'(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}')),
    ('slack', re.compile(r'xox[baprs]-[A-Za-z0-9-]{10,}')),
    ('aws-access-key-id', re.compile(r'AKIA[0-9A-Z]{16}')),
    ('google-api-key', re.compile(r'(?<![0-9A-Za-z_-])AIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])')),
    ('jwt', re.compile(r'\beyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]*')),
)

_BEARER = re.compile(r'(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]{8,}')

_BASIC = re.compile(r'(?i)(\bauthorization["\']?\s*[:=]\s*["\']?basic\s+)[A-Za-z0-9+/=]{4,}')

_URL_CREDENTIALS = re.compile(
    r'(?i)(?P<scheme>[a-z][a-z0-9+.-]*://)[^/\s@:]+:[^/\s@]*@'
)

_ASSIGN = re.compile(
    r'(?i)(?P<key>["\']?(?:aws[_-]?secret[_-]?access[_-]?key|api[_-]?key|secret'
    r'|token|password|passwd|pwd)["\']?)'
    r'(?P<sep>\s*[:=]\s*)'
    r'(?P<value>"[^"\n]*"|\'[^\'\n]*\'|[^\s"\']+)'
)

_ENV = re.compile(
    r'(?m)^(?P<indent>[ \t]*)(?P<key>[A-Z][A-Z0-9_]{2,})(?P<sep>\s*=\s*)(?P<value>\S.*)$'
)


# --- replacements ----------------------------------------------------------

def _replace_value(match: Match[str]) -> str:
    """Keep everything before the value and drop the value itself."""
    value = match.group('value')
    prefix = match.string[match.start():match.start('value')]
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        return f'{prefix}{value[0]}{REDACTED}{value[0]}'
    return f'{prefix}{REDACTED}'


def _keep_prefix(match: Match[str]) -> str:
    """Redact the credential but keep its scheme word (``Bearer``/``Basic``)."""
    return f'{match.group(1)}{REDACTED}'


def _replace_url_credentials(match: Match[str]) -> str:
    """Drop the whole userinfo pair from ``scheme://user:pass@host``."""
    return f'{match.group("scheme")}{REDACTED}@'


# --- public API ------------------------------------------------------------

def redact(text: str) -> tuple[str, bool]:
    """Return ``(clean_text, changed)`` with credential values removed.

    ``changed`` is true only when the returned text differs from the input,
    so re-redacting an already cleaned string does not raise a false alarm.
    """
    if not text:
        return text, False
    original = text
    text = _PRIVATE_KEY.sub(REDACTED, text)
    for _name, pattern in _TOKEN_PATTERNS:
        text = pattern.sub(REDACTED, text)
    text = _BEARER.sub(_keep_prefix, text)
    text = _BASIC.sub(_keep_prefix, text)
    text = _URL_CREDENTIALS.sub(_replace_url_credentials, text)
    text = _ASSIGN.sub(_replace_value, text)
    text = _ENV.sub(_replace_value, text)
    return text, text != original
