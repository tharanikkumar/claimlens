"""Three chunking strategies, all returning chunks with character offsets.

* fixed      – sliding character window with overlap; ignores document structure
* recursive  – splits on headings, then paragraphs, then lines, then sentences,
               until each piece fits (the approach popularised by LangChain)
* semantic   – embeds sentences and starts a new chunk where the meaning shifts
               (cosine distance between neighbours above a percentile), never across a heading

Each chunk also records the heading path it starts under, so pipelines can
optionally prepend it to the text that gets embedded ("contextual headers").
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
SENTENCE_END = re.compile(r"(?<=[.!?:])\s+(?=[A-Z\"(*$\-])")


@dataclass
class Chunk:
    id: str
    doc: str
    text: str
    start: int
    end: int
    section: str = ""

    def embed_text(self, contextual: bool) -> str:
        return f"{self.section}\n{self.text}" if contextual and self.section else self.text


def heading_paths(text: str) -> list[tuple[int, str]]:
    """(offset, 'H1 > H2 > H3') for every heading, in order."""
    stack: list[tuple[int, str]] = []
    out = []
    for m in HEADING.finditer(text):
        level, title = len(m.group(1)), m.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        out.append((m.start(), " > ".join(t for _, t in stack)))
    return out


def _section_at(paths: list[tuple[int, str]], offset: int) -> str:
    cur = ""
    for pos, path in paths:
        if pos > offset:
            break
        cur = path
    return cur


def _finish(doc: str, text: str, spans: list[tuple[int, int]], name: str) -> list[Chunk]:
    paths = heading_paths(text)
    out = []
    for i, (s, e) in enumerate(spans):
        body = text[s:e].strip()
        if not body or HEADING.fullmatch(body):
            continue
        lead = len(text[s:e]) - len(text[s:e].lstrip())
        out.append(Chunk(id=f"{doc}:{name}:{i:03d}", doc=doc, text=body, start=s + lead,
                         end=s + lead + len(body), section=_section_at(paths, s + lead)))
    return out


# ---------------------------------------------------------------- fixed
def fixed_chunks(doc: str, text: str, size: int = 500, overlap: int = 60) -> list[Chunk]:
    spans, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):  # don't cut a word in half
            space = text.rfind(" ", start + size // 2, end)
            end = space if space > 0 else end
        spans.append((start, end))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        nxt = text.find(" ", start, end)
        start = nxt + 1 if nxt != -1 else start
    return _finish(doc, text, spans, "fixed")


# ---------------------------------------------------------------- recursive
SEPARATORS = [r"\n(?=#{1,3} )", r"\n\s*\n", r"\n", SENTENCE_END.pattern, r" "]


def _split(text: str, start: int, end: int, size: int, seps: list[str]) -> list[tuple[int, int]]:
    if end - start <= size or not seps:
        return [(start, end)]
    pattern = re.compile(seps[0])
    cuts = [m.end() for m in pattern.finditer(text, start, end)]
    if not cuts:
        return _split(text, start, end, size, seps[1:])
    pieces, prev = [], start
    for c in cuts + [end]:
        if c > prev:
            pieces.append((prev, c))
        prev = c
    out: list[tuple[int, int]] = []
    cur_s, cur_e = pieces[0]
    for s, e in pieces[1:]:
        if e - cur_s <= size:
            cur_e = e
        else:
            out.extend(_split(text, cur_s, cur_e, size, seps[1:]) if cur_e - cur_s > size else [(cur_s, cur_e)])
            cur_s, cur_e = s, e
    out.extend(_split(text, cur_s, cur_e, size, seps[1:]) if cur_e - cur_s > size else [(cur_s, cur_e)])
    return out


def recursive_chunks(doc: str, text: str, size: int = 600) -> list[Chunk]:
    # always break at headings first, so no chunk spans two sections
    bounds = [m.start() for m in HEADING.finditer(text)] + [len(text)]
    if not bounds or bounds[0] != 0:
        bounds = [0] + bounds
    spans: list[tuple[int, int]] = []
    for s, e in zip(bounds, bounds[1:]):
        spans.extend(_split(text, s, e, size, SEPARATORS[1:]))
    return _finish(doc, text, spans, "recursive")


# ---------------------------------------------------------------- semantic
def sentence_spans(text: str) -> list[tuple[int, int, bool]]:
    """(start, end, is_heading) for every sentence, list item and heading."""
    out = []
    pos = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped:
            if HEADING.match(stripped):
                s = pos + line.index(stripped)
                out.append((s, s + len(stripped), True))
            else:
                base = pos + line.index(stripped)
                last = 0
                for m in SENTENCE_END.finditer(stripped):
                    out.append((base + last, base + m.start(), False))
                    last = m.end()
                out.append((base + last, base + len(stripped), False))
        pos += len(line)
    return out


def semantic_chunks(doc: str, text: str, embed: Callable[[list[str]], np.ndarray],
                    percentile: float = 80, max_size: int = 900, min_size: int = 120) -> list[Chunk]:
    sents = sentence_spans(text)
    body = [(s, e) for s, e, h in sents if not h]
    if not body:
        return []
    vecs = embed([text[s:e] for s, e in body])
    dists = [1 - float(np.dot(vecs[i], vecs[i + 1])) for i in range(len(body) - 1)]
    cut = float(np.percentile(dists, percentile)) if dists else 1.0

    heading_starts = {s for s, _, h in sents if h}
    spans, cur_s, cur_e, bi = [], None, None, 0
    for s, e, is_heading in sents:
        if is_heading:
            if cur_s is not None:
                spans.append((cur_s, cur_e))
            cur_s = cur_e = None
            continue
        if cur_s is None:
            cur_s, cur_e = s, e
        else:
            shift = dists[bi - 1] > cut if bi > 0 else False
            too_big = e - cur_s > max_size
            if (shift and cur_e - cur_s >= min_size) or too_big:
                spans.append((cur_s, cur_e))
                cur_s = s
            cur_e = e
        bi += 1
    if cur_s is not None:
        spans.append((cur_s, cur_e))
    assert not heading_starts & {s for s, _ in spans}
    return _finish(doc, text, spans, "semantic")
