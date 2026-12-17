# Papers and citation

## The paper

**SeaMem: Structured Evidence Access for Long-Term Agent Memory**

| Item | Value |
|---|---|
| Authors | Zian Zhao, Mingxing Mu, Lu Mi |
| arXiv | arXiv:2612.13756v1 [cs.CL], 25 Oct 2026 |
| Link | <https://arxiv.org/abs/2612.13756> |
| Venue | ACL Rolling Review (ARR) submission (under review) |
| Code | `main` (plugin + engine); `paper-code` branch (full paper reproduction) |

BibTeX:

```bibtex
@article{zhao2026seamem,
  title   = {SeaMem: Structured Evidence Access for Long-Term Agent Memory},
  author  = {Zhao, Zian and Mu, Mingxing and Mi, Lu},
  journal = {arXiv preprint arXiv:2612.13756},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.13756}
}
```

## Review status

The paper is public on arXiv with its author list. It is also an ACL Rolling Review (ARR)
submission under review. If you are preparing a review or citing the submission,
follow the venue's anonymity policy; the repository uses the public arXiv
metadata.

## Paper code versus the harness plugin

The paper code is `engine/` plus the root scripts (`seamem.py`, `runner.py`,
`transport.py`, `scoring.py`, `prepare_mab.py`). That code produces the paper's
MemoryAgentBench results.

`plugin/` is a harness integration that is not described in the paper and does not
produce the paper's results. Do not present the plugin as a contribution of the
paper, and do not present its fixture as a paper benchmark. The plugin's measured
numbers are separate and are documented in [START-HERE.md](START-HERE.md).

## Related work material

`AgentShuffle_PDF/` is in the parent Jarvis directory, outside this repository. It
contains third-party papers collected for reading. They are not this project's
papers.

- Do not list them as SeaMem papers.
- Do not cite them as evidence for SeaMem's claims.
- If one is relevant to related work, cite the original authors and venue.
- Do not copy their text or figures into this repository.

## Adding more papers

If the authors supply prior arXiv IDs, add them here with the exact ID, the title,
the relationship to this paper (same paper, earlier version, or related work) and
the date added. Do not infer an arXiv ID from a title or a search result.
