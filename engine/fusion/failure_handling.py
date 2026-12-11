"""Classify execution failures without changing requests or provider policy."""
from collections.abc import Mapping


def _strings(values):
    return {value for value in values if isinstance(value, str)}


def failure_kind(value):
    """Accept a live exception or a saved stage failure; unknowns never retry."""
    row = dict(value) if isinstance(value, Mapping) else {
        'error_type': type(value).__name__, 'reason': str(value),
        'http_status': getattr(value, 'status_code', None),
        'failure_details': getattr(value, 'details', {}),
        'failure_kind': getattr(value, 'failure_kind', None),
        'provider_error': getattr(value, 'body', None),
    }
    details = row.get('failure_details') or {}
    details = details if isinstance(details, Mapping) else {}
    kinds = _strings(r.get('failure_kind') for r in (row, details))
    reasons = _strings(r.get('reason', r.get('failure_message')) for r in (row, details))
    names = _strings(r.get('error_type') for r in (row, details))
    status = row.get('http_status') or details.get('http_status')
    body = row.get('provider_error')
    codes = [r.get('provider_code') for r in (row, details)]
    if isinstance(body, Mapping):
        error = body.get('error', body)
        if isinstance(error, Mapping):
            codes.append(error.get('code'))
            inner = error.get('innererror')
            if isinstance(inner, Mapping):
                codes.append(inner.get('code'))
    codes = _strings(codes)
    if ('content_filter' in kinds or reasons & {
            'content_filtered', 'context_filtered', 'provider_refusal'} or codes & {
            'content_filter', 'content_filtered', 'context_filtered',
            'content_policy_violation', 'ResponsibleAIPolicyViolation'}):
        return 'content_filter'
    if 'fatal' in kinds or row.get('global_stop') or details.get('global_stop') or status in (401, 403):
        return 'fatal'
    if 'rate_limit' in kinds or status == 429 or 'RateLimitError' in names:
        return 'rate_limit'
    if ('transient_transport' in kinds or status in (408, 500, 502, 503, 504)
            or names & {'APITimeoutError', 'APIConnectionError', 'TimeoutError',
                        'ReadTimeout', 'ConnectTimeout', 'ConnectError',
                        'RemoteProtocolError', 'ConnectionResetError'}):
        return 'transient_transport'
    # A generic transport_exception can be a permanent bad request; its name
    # alone is not sufficient authority to resend.
    return 'execution_error'
