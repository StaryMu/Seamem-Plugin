"""Make the survey budget's token units explicit, without changing execution."""
from dataclasses import replace

import survey_interface as previous


INSTRUCTION = previous.INSTRUCTION.replace(
    'For survey, also include the required integer field budget.',
    'For survey, also include the required integer field budget: the read allowance in tokens.'
).replace(
    'budget is a required positive integer no greater than survey_cap.',
    "budget is the total token allowance shared across the selected Owners' descriptions and original passages (not a count of passages, Owners or rounds), and must be a positive integer no greater than survey_cap tokens."
)
assert INSTRUCTION != previous.INSTRUCTION
example = previous.example


def rewrite(request, *, enabled=True):
    if not enabled or request.stage != 'plan':
        return request
    return replace(previous.rewrite(request), instruction=INSTRUCTION)


class Backend(previous.Backend):
    def complete(self, request):
        return self.base.complete(rewrite(request))


def attach(memory, *, enabled=False):
    if enabled:
        memory.backend = Backend(memory.backend)
    return memory
