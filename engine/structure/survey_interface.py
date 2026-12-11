"""Instruction-only repair of the Revision 3i survey contract."""
from dataclasses import replace

import survey as survey


OLD_FIELDS = 'Return one JSON object with action, query, owners, families, retain, missing, answer, reason.'
NEW_FIELDS = OLD_FIELDS + ' For survey, also include the required integer field budget.'
OLD_ACTIONS = 'action is retrieve, global_search, browse, review, or finish.'
NEW_ACTIONS = 'action is retrieve, survey, global_search, browse, review, or finish.'
ANCHOR = 'retrieve reads selected Owners and Family scopes.'
CONTRACT = '''
survey reads a separate quota of distinct, best-matching originals from each selected Owner, with its derived description. retrieve ranks matching passages across the selected scopes; survey preserves a share for each selected scope. These are different evidence arrangements, not task categories.
For survey, owners must be a nonempty list of visible Owner handles, families must be empty, and budget is a required positive integer no greater than survey_cap. The host derives the per-Owner quota from this allowance and the existing token, byte and slot limits. Ranking uses clean_retrieval_query, or the Owner description when there is no match. A source root surveys its children, not its prefix; a whole small Owner is the source-ordered special case. Each admitted slice is atomic; deferred slices consume no read budget. Descriptions alone are not evidence, and sampling does not certify completeness.
survey_request_example in the payload is a valid syntax illustration using a currently visible handle and the current cap. Its action, Owner and allowance are not a recommendation for this question. Choose the operation and Owners according to the actual evidence needed. All existing finish, retain, review and Family semantics remain unchanged.
'''


def instruction():
    text = survey.baseline.INSTRUCTION
    for old in (OLD_FIELDS, OLD_ACTIONS, ANCHOR):
        assert text.count(old) == 1
    return text.replace(OLD_FIELDS, NEW_FIELDS).replace(OLD_ACTIONS, NEW_ACTIONS).replace(ANCHOR, ANCHOR + CONTRACT)


INSTRUCTION = instruction()


def example(payload):
    entries = payload['owner_directory']['entries']
    if not entries:
        return None
    return dict(action='survey', query='', owners=[entries[0]['handle']], families=[],
                retain=[], budget=payload['survey_cap'], missing='', answer=None,
                reason='Syntax illustration only; select the actual operation and scope for the question.')


def rewrite(request, *, enabled=True):
    if not enabled or request.stage != 'plan':
        return request
    assert request.instruction == survey.baseline.INSTRUCTION + '\n' + survey.INTERFACE
    return replace(request, instruction=INSTRUCTION,
                   payload=dict(request.payload, survey_request_example=example(request.payload)))


class Backend:
    def __init__(self, base):
        self.base = base

    def __getattr__(self, name):
        return getattr(self.base, name)

    def complete(self, request):
        return self.base.complete(rewrite(request))


def attach(memory, *, enabled=False):
    if enabled:
        # Attach beneath the existing V1/V2 wrappers so the final request is repaired.
        memory.backend = Backend(memory.backend)
    return memory
