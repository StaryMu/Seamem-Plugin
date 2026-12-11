"""Settings, token estimates and conservative accounting for deep recall.

Every hard ceiling is checked here before a request is dispatched: the 40-call
question cap lives in :class:`~seamem_plugin.deep_backend.ChatBackend`, while
this module owns the 272k input-token limit and the optional USD ceiling.  A USD
ceiling requires real per-million prices; without them the plugin refuses the
ceiling instead of pretending to enforce one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)

DEFAULT_INPUT_LIMIT = 272_000
MAX_QUESTION_CALLS = 40
DEFAULT_TIMEOUT = 600.0


class DeepError(RuntimeError):
    """Base class for deep-path failures."""


class DeepConfigError(DeepError):
    """The endpoint or budget configuration is unusable."""


class DeepBudgetError(DeepError):
    """A hard call, token or USD ceiling would be exceeded."""


class DeepCallError(DeepError):
    """The provider request or reply failed."""


_ENCODER: Any = None
_ENCODER_TRIED = False


def _encoder() -> Any:
    """Return an ``o200k_base`` encoder, or ``None`` for a rough fallback."""
    global _ENCODER, _ENCODER_TRIED
    if not _ENCODER_TRIED:
        _ENCODER_TRIED = True
        try:
            import tiktoken

            _ENCODER = tiktoken.get_encoding('o200k_base')
        except (ImportError, OSError, ValueError) as error:  # cache absent, no download
            logger.warning('deep recall tokenizer unavailable; using a character estimate: %s', error)
            _ENCODER = None
    return _ENCODER


def estimate_text(text: str) -> int:
    """Conservative token estimate for one message body."""
    encoder = _encoder()
    if encoder is not None:
        return 4 + len(encoder.encode(text, disallowed_special=()))
    return 4 + max(1, math.ceil(len(text) / 4))


def estimate_request(request: Mapping[str, Any]) -> int:
    """Mirror the upstream runner's request estimate."""
    messages = request.get('messages')
    if not isinstance(messages, list):
        return DEFAULT_INPUT_LIMIT + 1
    return 3 + sum(estimate_text(str(row.get('content', ''))) for row in messages
                   if isinstance(row, Mapping))


def _float_env(env: Mapping[str, str], name: str) -> float | None:
    raw = (env.get(name) or '').strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError as error:
        raise DeepConfigError(f'{name} must be a number, got {raw!r}') from error


def _mapping_env(env: Mapping[str, str], name: str) -> dict[str, Any]:
    raw = (env.get(name) or '').strip()
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except ValueError as error:
        raise DeepConfigError(f'{name} must be a JSON object: {error}') from error
    if not isinstance(value, dict):
        raise DeepConfigError(f'{name} must be a JSON object')
    return value


def _pair_env(env: Mapping[str, str], name: str) -> dict[str, str]:
    raw = (env.get(name) or '').strip()
    result: dict[str, str] = {}
    for row in raw.split(','):
        row = row.strip()
        if not row:
            continue
        old, _, new = row.partition(':')
        if not old or not new:
            raise DeepConfigError(f'{name} entries must be old:new, got {row!r}')
        result[old] = new
    return result


@dataclass(frozen=True)
class DeepSettings:
    """Endpoint, model, prices and request-shape overrides from ``SEAMEM_DEEP_*``."""

    base_url: str
    model: str
    api_key: str = field(repr=False)
    price_input: float | None = None
    price_output: float | None = None
    timeout: float = DEFAULT_TIMEOUT
    input_limit: int = DEFAULT_INPUT_LIMIT
    omit: tuple[str, ...] = ()
    rename: Mapping[str, str] = field(default_factory=dict)
    parameters: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> 'DeepSettings':
        """Read ``SEAMEM_DEEP_BASE_URL``, ``_API_KEY``, ``_MODEL`` and overrides."""
        env = os.environ if env is None else env
        base_url = (env.get('SEAMEM_DEEP_BASE_URL') or '').strip().rstrip('/')
        api_key = (env.get('SEAMEM_DEEP_API_KEY') or '').strip()
        model = (env.get('SEAMEM_DEEP_MODEL') or '').strip()
        if base_url and not (base_url.startswith('https://')
                             or base_url.startswith('http://127.0.0.1')
                             or base_url.startswith('http://localhost')):
            raise DeepConfigError('SEAMEM_DEEP_BASE_URL must use https (http is allowed only on loopback)')
        raw_timeout = _float_env(env, 'SEAMEM_DEEP_TIMEOUT')
        timeout = DEFAULT_TIMEOUT if raw_timeout is None else raw_timeout
        if timeout <= 0:
            raise DeepConfigError('SEAMEM_DEEP_TIMEOUT must be positive')
        raw_limit = _float_env(env, 'SEAMEM_DEEP_INPUT_TOKENS')
        limit = DEFAULT_INPUT_LIMIT if raw_limit is None else int(raw_limit)
        if limit <= 0:
            raise DeepConfigError('SEAMEM_DEEP_INPUT_TOKENS must be positive')
        omit = tuple(row.strip() for row in (env.get('SEAMEM_DEEP_OMIT') or '').split(',')
                     if row.strip())
        parameters = _mapping_env(env, 'SEAMEM_DEEP_PARAMETERS')
        if 'messages' in parameters:
            raise DeepConfigError('SEAMEM_DEEP_PARAMETERS may not replace messages')
        return cls(base_url=base_url, model=model, api_key=api_key,
                   price_input=_float_env(env, 'SEAMEM_DEEP_PRICE_INPUT'),
                   price_output=_float_env(env, 'SEAMEM_DEEP_PRICE_OUTPUT'),
                   timeout=timeout, input_limit=min(limit, DEFAULT_INPUT_LIMIT),
                   omit=omit, rename=_pair_env(env, 'SEAMEM_DEEP_RENAME'),
                   parameters=parameters)

    @property
    def configured(self) -> bool:
        """True only when endpoint, key and model are all present."""
        return bool(self.base_url and self.api_key and self.model)

    def require_prices(self) -> tuple[float, float]:
        """Return the two per-million prices or refuse a USD ceiling."""
        if self.price_input is None or self.price_output is None:
            raise DeepConfigError(
                'a USD ceiling needs SEAMEM_DEEP_PRICE_INPUT and SEAMEM_DEEP_PRICE_OUTPUT '
                '(USD per million tokens for the configured model)')
        return self.price_input, self.price_output


@dataclass(frozen=True)
class Reservation:
    """One conservative call reservation held before dispatch."""

    reserved_usd: float
    input_estimate: int
    output_estimate: int


class UsageLedger:
    """Calls, tokens and conservative USD accounting for one deep invocation."""

    def __init__(self, *, budget_usd: float | None = None,
                 price_input: float | None = None, price_output: float | None = None,
                 log_path: str | Path | None = None) -> None:
        if budget_usd is not None and budget_usd < 0:
            raise DeepConfigError('budget_usd must not be negative')
        if budget_usd is not None and (price_input is None or price_output is None):
            raise DeepConfigError(
                'a USD ceiling needs both input and output prices; set '
                'SEAMEM_DEEP_PRICE_INPUT and SEAMEM_DEEP_PRICE_OUTPUT')
        self.budget_usd = budget_usd
        self.price_input = price_input
        self.price_output = price_output
        self.log_path = Path(log_path) if log_path else None
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.unknown_usage_calls = 0
        self.spent_usd = 0.0
        self.reserved_usd = 0.0
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def usd_known(self) -> bool:
        return self.price_input is not None and self.price_output is not None

    def _charge(self, input_tokens: int, output_tokens: int) -> float:
        if not self.usd_known:
            return 0.0
        return (input_tokens * self.price_input + output_tokens * self.price_output) / 1_000_000

    def reserve(self, input_estimate: int, output_estimate: int, logical: str,
                stage: str) -> Reservation:
        """Hold a conservative amount; raise before dispatch when it breaks the cap."""
        amount = self._charge(int(input_estimate * 1.2), output_estimate)
        if self.budget_usd is not None and self.spent_usd + amount > self.budget_usd + 1e-12:
            raise DeepBudgetError(
                f'USD ceiling reached: spent {self.spent_usd:.6f} + reserve {amount:.6f} '
                f'> budget {self.budget_usd:.6f} before {logical}')
        self.spent_usd += amount
        self.reserved_usd += amount
        self._write({'event': 'reserve', 'logical': logical, 'stage': stage,
                     'input_estimate': input_estimate, 'output_estimate': output_estimate,
                     'reserved_usd': amount})
        return Reservation(amount, input_estimate, output_estimate)

    def settle(self, reservation: Reservation, usage: Any, logical: str,
               stage: str) -> None:
        """Replace a reservation with actual usage, or retain it when usage is unknown."""
        known = (isinstance(usage, Mapping)
                 and isinstance(usage.get('prompt_tokens'), int)
                 and isinstance(usage.get('completion_tokens'), int))
        self.calls += 1
        if known:
            actual = self._charge(usage['prompt_tokens'], usage['completion_tokens'])
            self.spent_usd += actual - reservation.reserved_usd
            self.reserved_usd = max(0.0, self.reserved_usd - reservation.reserved_usd)
            self.input_tokens += usage['prompt_tokens']
            self.output_tokens += usage['completion_tokens']
            self._write({'event': 'settle', 'logical': logical, 'stage': stage,
                         'input_tokens': usage['prompt_tokens'],
                         'output_tokens': usage['completion_tokens'], 'usd': actual})
        else:
            self.unknown_usage_calls += 1
            self.input_tokens += reservation.input_estimate
            self.output_tokens += reservation.output_estimate
            self._write({'event': 'settle_unknown', 'logical': logical, 'stage': stage,
                         'input_estimate': reservation.input_estimate,
                         'output_estimate': reservation.output_estimate,
                         'retained_reservation_usd': reservation.reserved_usd})

    def _write(self, row: Mapping[str, Any]) -> None:
        if self.log_path is None:
            return
        value = {'ts': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), **row}
        try:
            with self.log_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(value, ensure_ascii=False) + '\n')
        except OSError as error:  # accounting must never mask the real call
            logger.warning('could not append deep usage ledger %s: %s', self.log_path, error)

    def summary(self) -> dict[str, Any]:
        """A JSON-safe accounting summary for the CLI/MCP payload."""
        return {'calls': self.calls, 'input_tokens': self.input_tokens,
                'output_tokens': self.output_tokens,
                'unknown_usage_calls': self.unknown_usage_calls,
                'spent_usd': round(self.spent_usd, 6) if self.usd_known else None,
                'budget_usd': self.budget_usd,
                'log': str(self.log_path) if self.log_path else None}
