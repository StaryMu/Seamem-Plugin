"""Provider-neutral validation for the five existing semantic actions.

Validate before changing query state. Optional nulls are accepted only where
their meaning is unambiguous; references and search text are never guessed.
"""
from collections.abc import Mapping


class RequestError(ValueError):
    """A completed model response that needs correction, not a host failure."""


FIELD_CONTRACT = (
    "Field contract: query is text for retrieve/global_search; absent or null "
    "uses the previous missing requirement. browse accepts text or null/absent "
    "for an unranked page; during startup a nonempty query ranks the directory. "
    "review and finish do not use query. owners is a list of visible handles "
    "(including displayed children); absent/null means []. retain is a list of "
    "delivered handles; absent/null keeps the current working set, and [] clears "
    "it except on finish, which preserves it. missing is text or null; null or "
    "absent clears it. reason is text or null. offset is a nonnegative integer "
    "used only by browse. families is an optional list of displayed fN handles, "
    "allowed only on retrieve; absent/null means []. A families-only retrieve "
    "reads selected relationship endpoints without searching Owners. Supply "
    "owners as well to search those scopes after the endpoint reads. "
    "finish requires a nonempty text answer and admitted "
    "original evidence. No state changes are applied to a rejected request."
)


def validate_request(response, *, visible_owners, evidence, working, missing,
                     global_status, last_request, local_capacity, visible_families=()):
    if not isinstance(response, Mapping):
        raise RequestError('response must be an object')
    action = response.get('action')
    if not isinstance(action, str) or action not in {'retrieve','global_search','browse','review','finish'}:
        raise RequestError('unknown action')
    owners = response.get('owners')
    families = response.get('families')
    if families is None:
        families = []
    if (not isinstance(families, list)
            or any(not isinstance(h, str) or h not in visible_families for h in families)):
        raise RequestError('families must use displayed Family handles')
    families = list(dict.fromkeys(families))
    if families and action != 'retrieve':
        raise RequestError('families is supported only on retrieve')
    if owners is None:
        owners = []
    if not isinstance(owners, list) or any(not isinstance(h,str) or h not in visible_owners for h in owners):
        raise RequestError('owners must use visible directory handles')
    retain = response.get('retain')
    if retain is None or (action == 'finish' and retain == []):
        retain = list(working)
    if not isinstance(retain,list) or any(not isinstance(h,str) or h not in evidence for h in retain):
        raise RequestError('retain must use delivered evidence handles')
    retained = list(dict.fromkeys(retain))
    reason = response.get('reason')
    if reason is None:
        reason = ''
    if not isinstance(reason,str):
        raise RequestError('reason must be text or null')
    missing_value = response.get('missing')
    if missing_value is None:
        missing_value = ''
    if not isinstance(missing_value,str):
        raise RequestError('missing must be text or null')
    query = ''
    if action in {'retrieve','global_search','browse'}:
        query = response.get('query')
        if query is None or query == '':
            query = '' if action == 'browse' else missing
        if not isinstance(query,str):
            raise RequestError('query must be text')
    offset = 0
    if action == 'browse':
        offset = response.get('offset', 0)
        if type(offset) is not int or offset < 0:
            raise RequestError('invalid catalog offset')
    answer = response.get('answer')
    if action == 'finish' and (not isinstance(answer,str) or not answer.strip() or not evidence):
        raise RequestError('finish requires an answer and retrieved original evidence; directory hints alone are insufficient')
    signature = (action, query, tuple(owners), tuple(retained))
    if families:
        signature += (tuple(families),)
    if action != 'finish' and signature == last_request and not reason.strip():
        raise RequestError('repeat requires a concrete reason or a changed operation')
    if action == 'global_search':
        if not global_status['eligible']:
            raise RequestError('global_search requires two distinct local retrieval attempts after bootstrap and is allowed once')
        if not missing_value.strip() or not reason.strip():
            raise RequestError('global_search requires a concrete missing requirement and explanation of route insufficiency')
    if action == 'retrieve':
        if not global_status['bootstrap'] and not owners and not families:
            raise RequestError('local retrieve requires Owner handles; browse available directories or use eligible global_search')
        if not global_status['used'] and local_capacity <= 0:
            raise RequestError('local evidence allowance exhausted; reserved capacity remains for eligible global_search')
    return dict(action=action, owners=owners, families=families, retain=retained, query=query,
                missing=missing_value, reason=reason, answer=answer, offset=offset,
                signature=signature)
