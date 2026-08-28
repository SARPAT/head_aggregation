"""Prefix/body/suffix split for RULER Variable Tracking samples.

Validated against RULER's variable_tracking.py generator output:
- header marks end of instruction prefix
- q_marker (no leading \n — RULER emits a literal backslash-n before
  the real question, not an actual newline) marks start of the
  real question; rindex() is required since the ICL few-shot
  example embeds an earlier, syntactically different match.
"""

HEADER = "the following text.\n\n"
Q_MARKER = "Question: Find all variables"


def split_vt_sample(text: str) -> tuple[str, str, str]:
    """Split a RULER VT 'input' string into (prefix, body, suffix).

    body = the reusable haystack (cacheable segment)
    prefix/suffix = non-reuse instruction + question (Sparse-Q region)
    """
    p_end = text.index(HEADER) + len(HEADER)
    q_start = text.rindex(Q_MARKER)
    return text[:p_end], text[p_end:q_start], text[q_start:]
