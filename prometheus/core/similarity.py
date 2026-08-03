"""One definition of "how alike are these two pieces of text".

Three mechanisms in this codebase need to ask that question, and they must not
answer it three different ways:

- the **duplicate-goal guard** — is this candidate goal a thing the entity
  already wants? (`core/goals.goal_similarity`)
- **identity validation** — is this proposed interest/value the prompt's own
  example handed back? (`core/identity.validate_identity_text`)
- **working memory** — is this new item the same thought the entity already
  has in front of it? (`memory/working.WorkingMemory.add`)

The functions lived in `core/goals.py` until the second and third caller
appeared. They moved here rather than being imported from the goal layer,
because a memory store reaching into the intentionality layer for a string
helper is a dependency nobody would choose on purpose; `goals.py` imports them
back, so every existing call site and test is unchanged.

Two readings, deliberately kept distinct:

- `word_overlap` is **directional** — "how much of this needle appears in that
  haystack" — which is what progress extraction and the restatement guard want.
- `text_similarity` is **symmetric** (Jaccard) — neither argument order nor
  length can inflate it — which is what duplicate detection wants: a two-word
  title sits entirely inside a longer unrelated one and scores 1.0 on the
  directional reading.
"""

from __future__ import annotations

import re

# Words shorter than this carry no signal for overlap heuristics.
MIN_CONTENT_WORD_LEN = 4


def content_words(text: str) -> set[str]:
    """Lowercased words long enough to carry meaning."""
    return {
        w for w in re.findall(r"[a-zA-Z_][a-zA-Z_'-]*", text.lower())
        if len(w) >= MIN_CONTENT_WORD_LEN
    }


def word_overlap(needle: str, haystack: str) -> float:
    """Fraction of `needle`'s content words that appear in `haystack`."""
    words = content_words(needle)
    if not words:
        return 0.0
    hay = content_words(haystack)
    return len(words & hay) / len(words)


def text_similarity(a: str, b: str) -> float:
    """Symmetric content-word overlap (Jaccard) between two texts.

    `word_overlap` is deliberately directional — "how much of this question
    did that action address" — which is the wrong shape for duplicate
    detection: a two-word title sits entirely inside a longer one without the
    two naming the same goal. Jaccard is symmetric, so neither argument order
    nor length can inflate the score. Texts with no content words score 0.0:
    no signal is not evidence of duplication.
    """
    words_a = content_words(a)
    words_b = content_words(b)
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)
