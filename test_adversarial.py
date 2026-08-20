"""Adversarial fixtures.

The sample PDF is unrealistically clean -- uniform markers, one-paragraph
answers, no numbering restarts. A strategy tuned only to it scores 100% and
breaks on the first real document. These cases cover the failure modes that
actually occur.
"""
from __future__ import annotations

import sys

from qa_chunker.contracts import ExtractedDoc, ExtractedPage
from qa_chunker.figures import FIG_CLOSE_RE, FIG_OPEN_RE
from qa_chunker.pipeline import chunk_document

PASS, FAIL = "PASS", "FAIL"
results: list[tuple[str, str, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    results.append((PASS if condition else FAIL, name, detail))


def run(pages: list[str], doc_id: str, title: str = "Fixture"):
    doc = ExtractedDoc(
        doc_id=doc_id,
        source_path="<memory>",
        pages=[ExtractedPage(i + 1, text) for i, text in enumerate(pages)],
        title=title,
    )
    return chunk_document(doc, use_llm=False)


# --- 1. Q&A-only document (no leading context) --------------------------------
qa_only = run(
    [
        "Question 1. What is the capital of France?\n"
        "Answer. Paris is the capital of France.\n"
        "Question 2. What is the capital of Japan?\n"
        "Answer. Tokyo is the capital of Japan.",
        "Question 3. What is the capital of Peru?\n"
        "Answer. Lima is the capital of Peru.\n"
        "Question 4. What is the capital of Kenya?\n"
        "Answer. Nairobi is the capital of Kenya.",
    ],
    "qa_only",
)
check("qa-only: parses all pairs", len(qa_only.pairs) == 4, f"got {len(qa_only.pairs)}")
check("qa-only: no context region", not qa_only.has_context_region)
check("qa-only: strategy is 'none'", qa_only.context_strategy == "none",
      qa_only.context_strategy)
check("qa-only: same code path, no crash", len(qa_only.chunks) == 4,
      f"{len(qa_only.chunks)} chunks")


# --- 2. Figure spanning a page break ------------------------------------------
spanning = run(
    [
        "Reference Handbook\nPage 1\nIntroduction text about the region.\n"
        '<figure id="f1" alt="Rainfall chart">\n'
        "Figure 1. Rainfall by quarter.",
        "Reference Handbook\nPage 2\n"
        "Bars show Q1 12mm, Q2 40mm, Q3 88mm, Q4 30mm.\n"
        "Note. Values are illustrative.\n"
        "</figure>\n"
        "Question 1. What does the rainfall chart show?\n"
        "Answer. It shows rainfall rising to a Q3 peak.\n"
        "Question 2. What is the capital of Chile?\n"
        "Answer. Santiago.\n"
        "Question 3. Is the chart authoritative?\n"
        "Answer. No, the values are illustrative.",
    ],
    "spanning",
)
figs = {c.chunk_id: c for c in spanning.chunks}
span_fig_chunks = [c for c in spanning.chunks if c.fig_ids]
check("page-spanning figure: exactly one figure found", spanning.figures_found == 1,
      f"got {spanning.figures_found}")
check("page-spanning figure: tags balanced everywhere",
      all(len(FIG_OPEN_RE.findall(c.payload_text)) == len(FIG_CLOSE_RE.findall(c.payload_text))
          for c in spanning.chunks))
check("page-spanning figure: survives into a chunk", bool(span_fig_chunks))
check("page-spanning figure: trapped page header removed from body",
      all("Reference Handbook" not in c.payload_text.split("<figure")[-1]
          for c in span_fig_chunks))
check("page-spanning figure: pairs still parsed", len(spanning.pairs) == 3,
      f"got {len(spanning.pairs)}")


# --- 3. "Q1 Q2 Q3 Q4" axis labels must not be read as question anchors --------
check("axis labels: chart quarters did not split the document",
      spanning.pairs[0].question.startswith("What does the rainfall chart"),
      spanning.pairs[0].question[:60])


# --- 4. Numbered table of contents must not be read as the Q&A region ---------
toc = run(
    [
        "Handbook\n"
        "Table of Contents\n"
        "1. Overview .......... page 2\n"
        "2. Methods ........... page 3\n"
        "3. Results ........... page 4\n"
        "4. Discussion ........ page 5\n"
        "5. Appendix .......... page 6\n"
        "Overview\n"
        "This handbook explains the measurement method in detail.",
        "Question 1. What does the handbook explain?\n"
        "Answer. It explains the measurement method.\n"
        "Question 2. How many sections are listed?\n"
        "Answer. Five sections are listed.\n"
        "Question 3. Where is the appendix?\n"
        "Answer. On page 6.",
    ],
    "toc",
)
check("toc trap: dialect is 'question_word', not 'bare_number'",
      toc.dialect == "question_word", str(toc.dialect))
check("toc trap: exactly 3 pairs, TOC not parsed as questions",
      len(toc.pairs) == 3, f"got {len(toc.pairs)}")
check("toc trap: TOC stayed in the context region",
      any("Table of Contents" in u.title or "Overview" in u.text for u in toc.context_units))


# --- 5. Figure inside an answer -----------------------------------------------
inline = run(
    [
        "Notes\n"
        "Question 1. What is shown in the summary graphic?\n"
        "Answer. The graphic summarises the result.\n"
        '<figure id="f9" alt="Result summary">\n'
        "Figure 9. Result summary.\n"
        "Question 2 of the survey scored highest.\n"
        "Bars: A 10, B 20, C 30.\n"
        "</figure>\n"
        "That concludes the summary.\n"
        "Question 2. What scored highest?\n"
        "Answer. Option C scored highest.\n"
        "Question 3. Is this final?\n"
        "Answer. No, it is provisional.",
    ],
    "inline",
)
check("figure in answer: 3 pairs parsed (figure text did not create a 4th)",
      len(inline.pairs) == 3, f"got {len(inline.pairs)}")
check("figure in answer: figure stayed inside pair 1",
      bool(inline.pairs[0].fig_ids), str(inline.pairs[0].fig_ids))
check("figure in answer: 'Question 2 of the survey' inside the block was inert",
      inline.pairs[1].question.startswith("What scored highest"),
      inline.pairs[1].question[:60])
check("figure in answer: tags balanced",
      all(len(FIG_OPEN_RE.findall(c.payload_text)) == len(FIG_CLOSE_RE.findall(c.payload_text))
          for c in inline.chunks))


# --- 6. Unclosed figure tag ---------------------------------------------------
broken = run(
    [
        "Broken Doc\n"
        '<figure id="f0" alt="Truncated figure">\n'
        "Figure 0. This block never closes.\n"
        "Question 1. Does the parser survive?\n"
        "Answer. Yes, it repairs and flags.\n"
        "Question 2. Is the damage reported?\n"
        "Answer. Yes, in corpus_problems.\n"
        "Question 3. Any silent data loss?\n"
        "Answer. No.",
    ],
    "broken",
)
check("unclosed figure: pipeline did not crash", True)
check("unclosed figure: repair was reported, not silent",
      any("repaired" in p for p in broken.corpus_problems),
      "; ".join(broken.corpus_problems) or "nothing reported")
check("unclosed figure: emitted tags still balanced",
      all(len(FIG_OPEN_RE.findall(c.payload_text)) == len(FIG_CLOSE_RE.findall(c.payload_text))
          for c in broken.chunks))


# --- 7. Alternative marker dialect (Q: / A:) ----------------------------------
dialect = run(
    [
        "Q: What is the boiling point of water at sea level?\n"
        "A: 100 degrees Celsius.\n"
        "Q: What is the freezing point?\n"
        "A: 0 degrees Celsius.\n"
        "Q: What unit is used?\n"
        "A: Degrees Celsius.",
    ],
    "dialect",
)
check("dialect Q:/A: detected", dialect.dialect == "q_colon", str(dialect.dialect))
check("dialect Q:/A: parses 3 pairs", len(dialect.pairs) == 3, f"got {len(dialect.pairs)}")


# --- 8. Control: prove masking is what provides the guarantee -----------------
# Narration containing a real "Question N." / "Answer." line is the case that
# actually collides. With masking disabled the parser invents a phantom pair and
# splits the figure across two chunks, leaving both with unpaired tags.
COLLIDING = (
    "Survey Notes\n"
    "Question 1. What did the survey graphic show?\n"
    "Answer. It showed the distribution of responses.\n"
    '<figure id="f9" alt="Survey response chart">\n'
    "Figure 9. Survey responses by item.\n"
    "Question 4. Which bar is tallest?\n"
    "Answer. Bar C, at 30 responses.\n"
    "Bars: A 10, B 20, C 30.\n"
    "</figure>\n"
    "Question 2. What scored highest?\n"
    "Answer. Option C scored highest.\n"
    "Question 3. Is this final?\n"
    "Answer. No, it is provisional."
)

masked = run([COLLIDING], "collide")
check("colliding narration: no phantom pair invented", len(masked.pairs) == 3,
      f"got {len(masked.pairs)}")
check("colliding narration: figure not split across chunks",
      all(len(FIG_OPEN_RE.findall(c.payload_text)) == len(FIG_CLOSE_RE.findall(c.payload_text))
          for c in masked.chunks))

import qa_chunker.pipeline as _pipeline

_original_mask = _pipeline.mask_figures
try:
    _pipeline.mask_figures = lambda lines: (lines, {})
    unmasked = run([COLLIDING], "collide_unmasked")
finally:
    _pipeline.mask_figures = _original_mask

_broken = [
    c.chunk_id for c in unmasked.chunks
    if len(FIG_OPEN_RE.findall(c.payload_text)) != len(FIG_CLOSE_RE.findall(c.payload_text))
]
check("control: without masking a phantom pair IS invented",
      len(unmasked.pairs) == 4, f"got {len(unmasked.pairs)}")
check("control: without masking the figure IS split",
      len(_broken) == 2, f"broken chunks: {_broken}")


# --- 9. The real input contract: content + pages ------------------------------
import json
import tempfile

from qa_chunker.contracts import ExtractedDoc as _Doc
from qa_chunker.loader import ExtractionFormatError, align_pages, load_extraction


def run_content(content: str, pages: list[str], doc_id: str, title: str = "Fixture"):
    doc = _Doc(
        doc_id=doc_id,
        source_path="<memory>",
        pages=[ExtractedPage(i + 1, t) for i, t in enumerate(pages)],
        content=content,
        title=title,
    )
    return chunk_document(doc, use_llm=False)


FIG = (
    "<figure>\n"
    "<narration>Rainfall chart. Bars show Q1 12mm, Q2 40mm, Q3 88mm, Q4 30mm. "
    "Question 4. Which quarter is wettest? Q3 is wettest. "
    "Note. Values are illustrative.</narration>\n"
    "<bloburl>https://blob.example.net/x/rain.png</bloburl>\n"
    "</figure>"
)
CONTENT = (
    "# Regional Handbook\n\n"
    "The handbook introduces the measurement method.\n\n"
    "## Rainfall\n\n"
    f"{FIG}\n\n"
    "Rainfall peaks in the third quarter.\n\n"
    "| Region | Rainfall |\n|---|---|\n| North | High |\n| South | Low |\n\n"
    "## Questions\n\n"
    "### Question 1. What does the rainfall chart show?\n\n"
    "Answer. It shows rainfall peaking in Q3.\n\n"
    "**Question 2.** What is the capital of Chile?\n\n"
    "**Answer.** Santiago.\n\n"
    "### Question 3. Is the chart authoritative?\n\n"
    "Answer. No, the values are illustrative.\n"
)
PAGES = [
    "Regional Handbook\nThe handbook introduces the measurement method.\nRainfall\n"
    "Rainfall peaks in the third quarter.\nRegion Rainfall North High South Low",
    "Questions\nQuestion 1. What does the rainfall chart show?\n"
    "Answer. It shows rainfall peaking in Q3.\nQuestion 2. What is the capital of Chile?\n"
    "Answer. Santiago.\nQuestion 3. Is the chart authoritative?\n"
    "Answer. No, the values are illustrative.",
]

real = run_content(CONTENT, PAGES, "real_fmt")
check("real format: parsed from content", real.line_source == "content", real.line_source)
check("real format: 3 pairs parsed", len(real.pairs) == 3, f"got {len(real.pairs)}")
check("real format: markdown heading marker '### Question 1' recognised",
      real.pairs[0].question.startswith("What does the rainfall chart"),
      real.pairs[0].question[:50])
check("real format: bold marker '**Question 2.**' recognised",
      real.pairs[1].question.startswith("What is the capital of Chile"),
      real.pairs[1].question[:50])
check("real format: emphasis stripped from question text",
      "**" not in real.pairs[1].question and "**" not in real.pairs[1].answer,
      real.pairs[1].question[:50])
check("real format: 'Question 4.' inside narration did NOT create a pair",
      len(real.pairs) == 3 and all("wettest" not in p.question.lower() for p in real.pairs))
check("real format: pipe table became one unit",
      any(u.kind == "table" for u in real.context_units),
      str([u.kind for u in real.context_units]))
check("real format: figure became its own context unit",
      any(u.kind == "figure" for u in real.context_units))

# The blob URL is a storage pointer. It must reach metadata and nothing else.
_all_text = " ".join(c.embedding_text + c.payload_text for c in real.chunks)
check("bloburl: never appears in any text field", "blob.example.net" not in _all_text)
check("bloburl: reaches chunk metadata",
      any(f.get("blob_url", "").startswith("https://blob.example.net")
          for c in real.chunks for f in c.figures))
check("narration: reaches payload text",
      any("rainfall peaking" in c.payload_text.lower() or "Rainfall chart" in c.payload_text
          for c in real.chunks))

# --- 10. Page alignment -------------------------------------------------------
_doc_pages = [ExtractedPage(1, PAGES[0]), ExtractedPage(2, PAGES[1])]
_align = align_pages(CONTENT, _doc_pages)
check("alignment: every page located by anchor", _align.quality == 1.0, f"{_align.quality:.0%}")
check("alignment: page 2 starts at the Questions section",
      CONTENT[_align.spans[1].start:].lstrip().startswith("## Questions"),
      CONTENT[_align.spans[1].start:][:40])
_qa_pages = {p for pair in real.pairs for p in pair.pages}
check("alignment: Q&A pairs attributed to page 2", _qa_pages == {2}, str(sorted(_qa_pages)))

# --- 11. Figure with empty narration ------------------------------------------
empty_narr = run_content(
    '# Doc\n\nIntro text here.\n\n<figure>\n<narration></narration>\n'
    "<bloburl>https://blob.example.net/y/photo.jpg</bloburl>\n</figure>\n\n"
    "Question 1. Is there a photo?\n\nAnswer. Yes.\n\n"
    "Question 2. Is it narrated?\n\nAnswer. No.\n\n"
    "Question 3. Does it still chunk?\n\nAnswer. Yes.\n",
    ["Doc\nIntro text here.\nQuestion 1. Is there a photo?\nAnswer. Yes.\n"
     "Question 2. Is it narrated?\nAnswer. No.\nQuestion 3. Does it still chunk?\nAnswer. Yes."],
    "empty_narr",
)
check("empty narration: pipeline survives", len(empty_narr.pairs) == 3,
      f"got {len(empty_narr.pairs)}")
check("empty narration: caption falls back to the image filename",
      any("photo.jpg" in f["caption"] for f in empty_narr.figures.values()),
      str([f["caption"] for f in empty_narr.figures.values()]))
check("empty narration: flagged as un-narrated",
      any(not f["has_narration"] for f in empty_narr.figures.values()))

# --- 12. Code fence containing a question marker ------------------------------
fenced = run_content(
    "# Doc\n\nIntro.\n\n```\nQuestion 9. Not a real question.\nAnswer. Not real.\n```\n\n"
    "Question 1. Is the fence ignored?\n\nAnswer. Yes.\n\n"
    "Question 2. Really?\n\nAnswer. Yes.\n\n"
    "Question 3. Good.\n\nAnswer. Fine.\n",
    ["Doc\nIntro.\nQuestion 1. Is the fence ignored?\nAnswer. Yes.\n"
     "Question 2. Really?\nAnswer. Yes.\nQuestion 3. Good.\nAnswer. Fine."],
    "fenced",
)
check("code fence: markers inside a fence are inert", len(fenced.pairs) == 3,
      f"got {len(fenced.pairs)}")

# --- 13. Loader validation ----------------------------------------------------
def _load_tmp(payload: str):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        fh.write(payload)
        return fh.name


for label, payload in (
    ("malformed JSON", "{not json"),
    ("missing content", '{"pages": [{"text": "x", "page_number": 1}]}'),
    ("empty content", '{"content": "   ", "pages": []}'),
    ("bad page_number", '{"content": "x", "pages": [{"text": "a", "page_number": "one"}]}'),
):
    try:
        load_extraction(_load_tmp(payload))
        check(f"loader rejects {label}", False, "no error raised")
    except ExtractionFormatError:
        check(f"loader rejects {label}", True)
    except Exception as exc:
        check(f"loader rejects {label}", False, f"wrong error: {type(exc).__name__}")

_ok = _load_tmp(json.dumps({"content": "# T\n\nBody text.", "pages": [{"text": "T Body text.", "page_number": 1}]}))
check("loader accepts a valid document", load_extraction(_ok).content.startswith("# T"))


# --- 14. Document-level context ----------------------------------------------
DOC_CTX_CONTENT = (
    "# Field Manual\n\n"
    "## Overview\n\n"
    "The manual covers sampling procedure and calibration.\n"
    "Calibration must be repeated every ninety days without exception.\n"
    "The reference thermometer is stored in cabinet B.\n\n"
    "## Scope\n\n"
    "This manual is illustrative and not a legal standard.\n\n"
    "## Questions\n\n"
    "Question 1. What is the capital of Norway?\n\nAnswer. Oslo.\n\n"
    "Question 2. How often must calibration be repeated, according to the overview?\n\n"
    "Answer. Every ninety days.\n\n"
    "Question 3. Where is the reference thermometer stored?\n\n"
    "Answer. In cabinet B.\n"
)
DOC_CTX_PAGES = [
    "Field Manual\nOverview\nThe manual covers sampling procedure and calibration.\n"
    "Calibration must be repeated every ninety days without exception.\n"
    "The reference thermometer is stored in cabinet B.\nScope\n"
    "This manual is illustrative and not a legal standard.",
    "Questions\nQuestion 1. What is the capital of Norway?\nAnswer. Oslo.\n"
    "Question 2. How often must calibration be repeated, according to the overview?\n"
    "Answer. Every ninety days.\nQuestion 3. Where is the reference thermometer stored?\n"
    "Answer. In cabinet B.",
]


def run_ctx(mode: str):
    doc = _Doc(
        doc_id=f"docctx_{mode}",
        source_path="<memory>",
        pages=[ExtractedPage(i + 1, t) for i, t in enumerate(DOC_CTX_PAGES)],
        content=DOC_CTX_CONTENT,
        title="Field Manual",
    )
    return chunk_document(doc, use_llm=False, inline_context=mode)


ref = run_ctx("reference")
dc = ref.document_context
check("doc context: built for a document with a context region", dc is not None)
check("doc context: id is stable", dc.context_id == "docctx_reference::doc_context",
      dc.context_id if dc else "-")
check("doc context: covers the pre-question pages only", dc.pages == [1], str(dc.pages))

# The whole point: it retains sentences the card and the linker both drop.
check("doc context: retains detail the card omits",
      "cabinet B" in dc.full_text and "cabinet B" not in dc.card,
      f"in_card={'cabinet B' in dc.card}")
check("doc context: retains the calibration interval verbatim",
      "ninety days" in dc.full_text)
check("doc context: does not contain the Q&A region",
      "capital of Norway" not in dc.full_text)

check("doc context: every qa chunk carries the join key",
      all(c.document_context_id == dc.context_id
          for c in ref.chunks if c.type == "qa_pair"))
_flagged = {c.qa_index for c in ref.chunks
            if c.type == "qa_pair" and c.requires_document_context}
_dependent = {c.qa_index for c in ref.chunks
              if c.type == "qa_pair" and c.dependency != "self_sufficient"}
check("doc context: 'requires' flag tracks dependency", _flagged == _dependent,
      f"{sorted(_flagged)} vs {sorted(_dependent)}")
check("doc context: reference mode leaves payloads alone",
      all(c.context_mode == "reference" for c in ref.chunks if c.type == "qa_pair"))
# Content strings are a poor discriminator here: a phrase from the context can
# legitimately reach a payload via the card or the linked excerpt, and can even
# appear in a pair's own answer. Whole-text containment is unambiguous.
INLINE_MARKER = "## Document context (full)"
check("doc context: reference mode does not inline the text",
      not any(INLINE_MARKER in c.payload_text or dc.full_text in c.payload_text
              for c in ref.chunks if c.type == "qa_pair"))

auto = run_ctx("auto")
_auto_qa = [c for c in auto.chunks if c.type == "qa_pair"]
_auto_inlined = [c for c in _auto_qa if c.context_mode == "inlined"]
check("doc context: auto inlines only the pairs that need it",
      {c.qa_index for c in _auto_inlined} == _dependent,
      f"{sorted(c.qa_index for c in _auto_inlined)} vs {sorted(_dependent)}")
_auto_dc = auto.document_context
check("doc context: auto delivers the context verbatim, in full",
      all(_auto_dc.full_text in c.payload_text for c in _auto_inlined))
check("doc context: auto leaves self-sufficient pairs lean",
      all(INLINE_MARKER not in c.payload_text
          for c in _auto_qa if not c.requires_document_context))

everything = run_ctx("all")
_all_qa = [c for c in everything.chunks if c.type == "qa_pair"]
_all_dc = everything.document_context
check("doc context: all inlines every pair",
      all(c.context_mode == "inlined" for c in _all_qa))
check("doc context: all delivers the context verbatim to every pair",
      all(_all_dc.full_text in c.payload_text for c in _all_qa))

# Inlining must never touch the embedding text -- that is the dilution the
# two-field split exists to prevent.
check("doc context: inlining never touches embedding_text",
      all(INLINE_MARKER not in c.embedding_text and _all_dc.full_text not in c.embedding_text
          for c in _all_qa))
check("doc context: embedding_text identical across modes",
      [c.embedding_text for c in _auto_qa] == [c.embedding_text for c in _all_qa])

# Cost is the reason reference is the default.
_tok = lambda s: max(1, round(len(s) / 4))
_ref_cost = sum(_tok(c.payload_text) for c in ref.chunks if c.type == "qa_pair")
_all_cost = sum(_tok(c.payload_text) for c in _all_qa)
check("doc context: inlining everywhere costs materially more",
      _all_cost > _ref_cost * 1.5, f"{_ref_cost} -> {_all_cost}")

# Q&A-only documents have no context to keep.
check("doc context: absent for a Q&A-only document", qa_only.document_context is None)
check("doc context: Q&A-only chunks carry no join key",
      all(not c.document_context_id for c in qa_only.chunks))

# Figures survive into the document-level text, without the blob pointer.
_figdoc = run_content(CONTENT, PAGES, "figdoc")
_fdc = _figdoc.document_context
check("doc context: figure narration present in full_text",
      "Rainfall chart" in _fdc.full_text)
check("doc context: blob url absent from full_text",
      "blob.example.net" not in _fdc.full_text)
check("doc context: figure tags balanced in full_text",
      len(FIG_OPEN_RE.findall(_fdc.full_text)) == len(FIG_CLOSE_RE.findall(_fdc.full_text)))


# --- 15. Q&A-only documents, found by structure -------------------------------
# Every chunk is exactly one pair, and the pairs are located from whatever
# structure the document actually uses -- not from one assumed format.

two_pairs = run_content(
    "Question 1. What is the boiling point of water?\n\nAnswer. 100 degrees Celsius.\n\n"
    "Question 2. And the freezing point?\n\nAnswer. 0 degrees Celsius.\n",
    ["Question 1. What is the boiling point of water?\nAnswer. 100 degrees Celsius.\n"
     "Question 2. And the freezing point?\nAnswer. 0 degrees Celsius."],
    "two_pairs",
)
check("qa-only short: a 2-pair document is not discarded",
      len(two_pairs.pairs) == 2, f"got {len(two_pairs.pairs)}")
check("qa-only short: one chunk per pair, nothing else",
      len(two_pairs.chunks) == 2 and all(c.type == "qa_pair" for c in two_pairs.chunks),
      f"{len(two_pairs.chunks)} chunks: {[c.type for c in two_pairs.chunks]}")

single = run_content(
    "Q: What is the capital of Peru?\n\nA: Lima.\n",
    ["Q: What is the capital of Peru?\nA: Lima."],
    "single",
)
check("qa-only short: a single-pair document parses",
      len(single.pairs) == 1, f"got {len(single.pairs)}")

# Heading-as-question, no answer marker anywhere.
heading_qa = run_content(
    "### What is the capital of France?\n\n"
    "Paris is the capital of France and its largest city.\n\n"
    "### What currency does France use?\n\n"
    "France uses the euro.\n\n"
    "### What language is spoken there?\n\n"
    "French is the official language.\n",
    ["What is the capital of France?\nParis is the capital of France and its largest city.\n"
     "What currency does France use?\nFrance uses the euro.\n"
     "What language is spoken there?\nFrench is the official language."],
    "heading_qa",
)
check("heading dialect: detected", heading_qa.dialect == "heading_question",
      str(heading_qa.dialect))
check("heading dialect: 3 pairs parsed", len(heading_qa.pairs) == 3,
      f"got {len(heading_qa.pairs)}")
check("heading dialect: question is the heading text",
      heading_qa.pairs[0].question.strip() == "What is the capital of France?",
      repr(heading_qa.pairs[0].question))
check("heading dialect: prose beneath became the answer",
      "Paris is the capital" in heading_qa.pairs[0].answer,
      repr(heading_qa.pairs[0].answer[:60]))
check("heading dialect: inferred answers are flagged, not silent",
      all("answer_inferred_no_marker" in p.parse_warnings for p in heading_qa.pairs))
check("heading dialect: one chunk per pair",
      sum(1 for c in heading_qa.chunks if c.type == "qa_pair") == 3)

# A marked question whose answer has no marker.
no_marker = run_content(
    "Question 1. What is photosynthesis?\n\n"
    "It is the process by which plants convert light into chemical energy.\n\n"
    "Question 2. Where does it occur?\n\n"
    "Mainly in the chloroplasts of leaf cells.\n\n"
    "Question 3. What gas is released?\n\n"
    "Oxygen is released as a by-product.\n",
    ["Question 1. What is photosynthesis?\n"
     "It is the process by which plants convert light into chemical energy.\n"
     "Question 2. Where does it occur?\nMainly in the chloroplasts of leaf cells.\n"
     "Question 3. What gas is released?\nOxygen is released as a by-product."],
    "no_marker",
)
check("no answer marker: 3 pairs parsed", len(no_marker.pairs) == 3,
      f"got {len(no_marker.pairs)}")
check("no answer marker: answer recovered from following prose",
      "chemical energy" in no_marker.pairs[0].answer,
      repr(no_marker.pairs[0].answer[:60]))
check("no answer marker: question not polluted with the answer",
      "chemical energy" not in no_marker.pairs[0].question,
      repr(no_marker.pairs[0].question))

# The TOC guard must still hold now that thresholds are looser.
toc_only = run_content(
    "# Handbook\n\nTable of Contents\n\n1. Overview .......... page 2\n\n"
    "2. Methods ........... page 3\n\n3. Results ........... page 4\n\n"
    "4. Discussion ........ page 5\n",
    ["Handbook\nTable of Contents\n1. Overview .......... page 2\n"
     "2. Methods ........... page 3\n3. Results ........... page 4\n"
     "4. Discussion ........ page 5"],
    "toc_only",
)
check("toc guard: a contents list alone yields no pairs",
      len(toc_only.pairs) == 0, f"got {len(toc_only.pairs)}: "
      f"{[p.question[:30] for p in toc_only.pairs]}")

# Q&A-only documents emit no context chunks and no document context.
for _name, _report in (("two_pairs", two_pairs), ("heading_qa", heading_qa),
                       ("no_marker", no_marker)):
    check(f"qa-only ({_name}): no context chunks emitted",
          all(c.type == "qa_pair" for c in _report.chunks),
          str([c.type for c in _report.chunks]))
    check(f"qa-only ({_name}): context strategy is 'none'",
          _report.context_strategy == "none", _report.context_strategy)


# --- 16. A single Q&A pair in a LONG document ---------------------------------
# Regression. Dialect detection used to require 3+ question anchors once a
# document exceeded 40 lines, so a long document holding one pair failed
# detection outright: zero pairs, and the whole document fell through to
# context sectioning. A five-section document came back as six identical-looking
# context chunks and no Q&A chunk at all.
#
# How many anchors a dialect needs is a property of the DIALECT (marker
# strength), never of the document's length.

def _long_single_pair(sections: int, lines_each: int = 8) -> str:
    parts = [
        "# India FAQ",
        "Question 1. What is the capital of India?",
        "Answer. New Delhi is the capital of India.",
    ]
    for name in ["Seat of government", "History", "Geography", "Administration", "Notes"][:sections]:
        parts.append(f"## {name}")
        parts.extend(f"Line {i} about {name.lower()}." for i in range(lines_each))
    return "\n\n".join(parts) + "\n"


long_one = run_content(
    _long_single_pair(5),
    ["India FAQ Question 1. What is the capital of India? Answer. New Delhi is the capital."],
    "long_one",
)
check("long single pair: the pair is found", len(long_one.pairs) == 1,
      f"got {len(long_one.pairs)} pairs, dialect={long_one.dialect}")
check("long single pair: exactly one chunk, not six",
      len(long_one.chunks) == 1, f"got {len(long_one.chunks)}: "
      f"{[c.type for c in long_one.chunks]}")
check("long single pair: that chunk is the Q&A pair",
      long_one.chunks[0].type == "qa_pair", long_one.chunks[0].type)
check("long single pair: no context chunks emitted",
      not any(c.type == "context_unit" for c in long_one.chunks))
check("long single pair: no duplicate chunk text",
      len({c.embedding_text for c in long_one.chunks}) == len(long_one.chunks))

# Detection must not depend on how long the document is.
_by_length = {}
for _sections in (1, 3, 5):
    for _lines in (2, 8, 30):
        _r = run_content(
            _long_single_pair(_sections, _lines),
            ["India FAQ Question 1. What is the capital of India? Answer. New Delhi."],
            f"len_{_sections}_{_lines}",
        )
        _by_length[(_sections, _lines)] = (len(_r.pairs), len(_r.chunks))
check("long single pair: result is independent of document length",
      set(_by_length.values()) == {(1, 1)}, str(_by_length))

# The same must hold for the Q:/A: dialect.
long_qcolon = run_content(
    "# FAQ\n\nQ: What is the capital of India?\n\nA: New Delhi.\n\n"
    + "\n\n".join(f"## S{i}\n\nBody line {i} with some detail." for i in range(12)),
    ["FAQ Q: What is the capital of India? A: New Delhi."],
    "long_qcolon",
)
check("long single pair: holds for the Q:/A: dialect",
      len(long_qcolon.pairs) == 1 and len(long_qcolon.chunks) == 1,
      f"pairs={len(long_qcolon.pairs)} chunks={len(long_qcolon.chunks)}")

# ...and the guards that the relaxed thresholds could have weakened must hold.
long_toc = run_content(
    "# Handbook\n\n## Table of Contents\n\n"
    + "\n\n".join(f"{i}. Section {i} .......... page {i + 1}" for i in range(1, 9))
    + "\n\n## Body\n\n"
    + "\n\n".join(f"Body paragraph {i} of the handbook." for i in range(20)),
    ["Handbook Table of Contents 1. Section 1 .......... page 2"],
    "long_toc",
)
check("long doc: a contents list still yields no pairs",
      len(long_toc.pairs) == 0,
      f"got {len(long_toc.pairs)}: {[p.question[:28] for p in long_toc.pairs]}")

rhetorical = run_content(
    "# Annual Report\n\n## Overview\n\nRevenue grew this year.\n\n"
    "## Why does this matter?\n\nBecause margins improved across every region.\n\n"
    "## Outlook\n\nWe expect steady growth.\n",
    ["Annual Report Overview Revenue grew this year."],
    "rhetorical",
)
check("long doc: one rhetorical heading is not treated as a Q&A document",
      len(rhetorical.pairs) == 0,
      f"got {len(rhetorical.pairs)}: {[p.question[:34] for p in rhetorical.pairs]}")


# --- report -------------------------------------------------------------------
width = max(len(name) for _s, name, _d in results)
print("=" * (width + 30))
print("ADVERSARIAL FIXTURES")
print("=" * (width + 30))
for status, name, detail in results:
    suffix = f"   [{detail}]" if detail and status == FAIL else ""
    print(f"  {status}  {name:<{width}}{suffix}")

failed = sum(1 for s, _n, _d in results if s == FAIL)
print(f"\n  {len(results) - failed}/{len(results)} passed")
sys.exit(1 if failed else 0)
