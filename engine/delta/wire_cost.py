"""Exact 006 request renderer for local input-token gates; no model calls."""
from copy import deepcopy
import tiktoken
from fusion.request_views import compact_evidence_views, host_policy_wire_view, _json_bytes
from fusion.wire_reference_view import compact_request
ENC=tiktoken.get_encoding('o200k_base')

def wire(semantic, template):
    payload, compacted=compact_evidence_views(semantic['payload'])
    payload, policy=host_policy_wire_view(payload)
    instruction=(
        '\nAn evidence view with same_items_as refers to that named evidence array '
        'in the payload, in the same order; omit_fields only removes the listed '
        'fields. Read the referenced original text and provenance; no evidence is omitted.'
        if compacted else '')
    if policy:
        instruction += (
            '\nPolicy parameters marked host_only_inventory are local verification '
            'inventories referenced by digest, not answer evidence. The host retains '
            'the original sealed proof. Use the supplied proof status, conclusion, '
            'witnesses and policy mode; do not infer omitted inventory contents.')
    request=deepcopy(template)
    request['messages']=[dict(role='system',content=semantic['instruction']+instruction+'\nReturn one JSON object.'),
        dict(role='user',content=_json_bytes(dict(stage=semantic['stage'],payload=payload)).decode('utf8'))]
    return compact_request(request,ENC)


def length(request):
    return 3+sum(4+len(ENC.encode(m['role']))+len(ENC.encode(m['content'],disallowed_special=())) for m in request['messages'])



def request_tokens(request):
    template = dict(model='gpt-5.4-mini', reasoning_effort='medium',
                    response_format={'type':'json_object'}, max_completion_tokens=65536)
    return length(wire(dict(stage=request.stage,instruction=request.instruction,
                            payload=request.payload),template))
