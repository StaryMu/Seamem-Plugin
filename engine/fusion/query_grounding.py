"""Query-local task/source roles and exact, addressed acquisition.

The model assigns roles. Search anchors must come from the task or read material.
Optional semantic expansions remain hypotheses, not new evidence or identities.
"""
from collections.abc import Mapping

from .contracts import ReadEvidence, ToolResult
from .semantic import exact_position


GROUNDING_INSTRUCTION = """Return query_target={task:{surface},examples:[{surface}]} when assigning roles.
Copy the actual request into task; mark demonstrations as examples. Copy exact text;
the host locates unique quotes. Supply start only to disambiguate repeated text.
This assigns roles, not a factual interpretation. The original
question remains unchanged. For locate/collect supply query_spans:[{handle,surface,start}]
instead of a free query. handle is question (inside task) or a visible eN. Combine the
missing relation in the task with the entity just read. Optional query_hint may paraphrase
the missing relation or describe a search hypothesis; it establishes no entity identity.
If role assignment is unresolved, exact question quotes may guide exploratory search,
but are marked unclassified, not established source identities. Read-evidence anchors
remain usable independently of question-role assignment. Repair roles when possible.
Do not use example/answer-option
names as established identities. When the request refers to an unnamed source, first
use inspect_source with a listed source_handle and start=0 (or a needed source offset).
Use source_catalog to address sources; previews are not evidence until read. Inspecting
an unrelated source does not bind a person or prove that two names denote one entity."""


def exact_span(text, proposal):
    """Strict check for already-bound addresses, including persisted proof replay."""
    if not isinstance(proposal, Mapping) or set(proposal) - {"surface", "start", "end"}:
        raise ValueError("an exact span requires surface and optional start/end")
    surface = proposal.get("surface")
    if not isinstance(surface, str) or not surface.strip():
        raise ValueError("exact span surface must be nonblank")
    start = exact_position(text, surface, proposal.get("start"))
    end = start + len(surface)
    if "end" in proposal and (type(proposal["end"]) is not int or proposal["end"] != end):
        raise ValueError("exact span end mismatch")
    return {"surface": surface, "start": start, "end": end}


def bind_span(text, proposal):
    """Bind a model quote; inaccurate coordinates cannot veto a unique exact quote.

    The quote itself is never rewritten. Repeated quotes still require an exact
    address. Persisted bindings use exact_span, never this proposal normalizer.
    """
    if not isinstance(proposal, Mapping) or set(proposal) - {"surface", "start", "end"}:
        raise ValueError("an exact span requires surface and optional start/end")
    try:
        return exact_span(text, proposal)
    except ValueError:
        return exact_span(text, {"surface": proposal.get("surface")})


class QueryGrounding:
    def __init__(self, question, sources):
        self.question = question
        self.sources = {f"s{i}": source for i, source in enumerate(sources)}
        self.target = None
        self.error = None
        self.last_search = None

    def bind(self, proposal):
        if self.target is not None:
            return
        try:
            if not isinstance(proposal, Mapping) or set(proposal) != {"task", "examples"}:
                raise ValueError("query_target requires task and examples")
            if not isinstance(proposal["examples"], list):
                raise ValueError("examples must be a list")
            task = bind_span(self.question, proposal["task"])
            examples = [bind_span(self.question, row) for row in proposal["examples"]]
            if any(task["start"] < row["end"] and row["start"] < task["end"] for row in examples):
                raise ValueError("task overlaps an example")
            self.target = {"task": task, "examples": examples}
            self.error = None
        except (KeyError, TypeError, ValueError) as exc:
            self.error = str(exc)

    def payload(self):
        # No text copied for free, and no unbounded catalogue of record sources.
        rows = list(self.sources.items())
        return {"query_target": self.target, "query_target_error": self.error,
                "role_status": "bound" if self.target is not None else "unclassified",
                "last_acquisition": self.last_search,
                "source_count": len(rows), "source_catalog": [
                    {"source_handle": handle, "source_id": s.source_id,
                     "source_version": s.source_version, "characters": len(s.raw_text),
                     **({"available_spans": list(s.available_spans)} if hasattr(s, "available_spans") else {})}
                    for handle, s in rows[:32]],
                "catalog_rule": "handles s0..s(source_count-1) follow immutable source order"}

    def search_text(self, args, evidence):
        self.last_search = None
        if (set(args) - {"query_spans", "query_hint"} or not isinstance(args.get("query_spans"), list)
                or not args["query_spans"]):
            raise ValueError("acquisition requires query_spans from task or read evidence")
        handles = {f"e{i}": item.text for i, item in enumerate(evidence.values())}
        parts, anchors = [], []
        for raw in args["query_spans"]:
            if not isinstance(raw, Mapping) or "handle" not in raw:
                raise ValueError("query span needs a handle")
            handle = raw["handle"]
            text = self.question if handle == "question" else handles[handle]
            span = bind_span(text, {k: v for k, v in raw.items() if k != "handle"})
            if handle == "question" and self.target is not None:
                task = self.target["task"]
                if not task["start"] <= span["start"] < span["end"] <= task["end"]:
                    raise ValueError("query anchor is outside the task; examples are not source anchors")
            parts.append(span["surface"])
            anchors.append({"handle": handle, **span})
        hint = args.get("query_hint")
        if hint is not None:
            if not isinstance(hint, str) or not hint.strip():
                raise ValueError("query_hint must be nonblank text")
            parts.append(hint)
        self.last_search = {
            "question_role_status": "bound" if self.target is not None else "unclassified",
            "anchors": anchors,
            "unclassified_question_anchor": self.target is None and any(a["handle"] == "question" for a in anchors),
            "establishes_entity_identity": False,
        }
        return " ".join(parts)

    def inspect(self, args, *, evidence, bytes_left, tokens_left, slots_left, token_counter):
        if set(args) - {"source_handle", "start"}:
            raise ValueError("unsupported source read arguments")
        source = self.sources[args.get("source_handle")]
        start = args.get("start", 0)
        if type(start) is not int or not 0 <= start < len(source.raw_text):
            raise ValueError("source read offset out of range")
        if min(bytes_left, tokens_left, slots_left) <= 0:
            return ToolResult(reason="no_evidence_in_budget")
        # One ordinary bounded read. Every byte/token is charged to the same query budget.
        end = min(len(source.raw_text), start + 1500)
        if hasattr(source, 'available_spans'):
            containing = next(((a, b) for a, b in source.available_spans if a <= start < b), None)
            if containing is None:
                return ToolResult(reason='source_span_unavailable')
            end = min(end, containing[1])
        while end > start and (len(source.raw_text[start:end].encode("utf8")) > bytes_left
                               or token_counter(source.raw_text[start:end]) > tokens_left):
            end = start + (end - start) // 2
        if end <= start or not source.raw_text[start:end].strip():
            return ToolResult(reason="no_evidence_in_budget")
        ref = source.ref(start, end)
        if ref in evidence:
            return ToolResult(reason="already_read")
        text = source.read(ref)
        return ToolResult(evidence=(ReadEvidence(ref, text, declared_metadata=source.metadata_for_ref(ref)),),
                          cost={"read_events": 1, "read_bytes": len(text.encode("utf8")),
                                "read_tokens": token_counter(text)})
