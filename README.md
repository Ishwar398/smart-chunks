# Q&A Chunking Strategy

One chunk per question/answer pair, for documents that lead with a context
section and for documents that are Q&A only. Same code path for both.

## Run it

Build a sample input in the extractor's JSON format, then chunk it:

```bash
python make_sample_input.py
```

```bash
python run_sample.py sample_input.json --doc-id india_ref
```

```bash
python test_adversarial.py
```

```bash
python test_service.py
```

## Input contract

The pipeline consumes your extractor's JSON:

```json
{
  "content": "Full markdown. Figures appear inline as
              <figure><narration>...</narration><bloburl>...</bloburl></figure>",
  "pages":   [{"text": "text on page", "page_number": 1}]
}
```

`content` and `pages` are both required and they carry different things:

- **`content` is authoritative.** It is the markdown, and it is the only place
  `<figure>` blocks appear. All parsing happens here.
- **`pages` is where page numbers live**, and chunks must cite pages for
  traceability.

So the loader **aligns pages onto content**. Alignment is anchor-based: each
page's opening text is canonicalised to lowercase alphanumerics (dropping
markdown syntax, pipe tables and punctuation, which differ between the two
representations) and located in the canonicalised content. Only the page START
is anchored — anchoring the end would fail whenever a figure sits mid-page,
since the figure exists in `content` but not in the page text. Page N runs to
the start of page N+1, and each boundary snaps to a line start so a heading is
never orphaned onto the previous page.

`report.page_alignment` reports the share of pages located by anchor rather than
interpolated. Anything below 100% means page citations are approximate for the
interpolated pages.

### Figures

`<narration>` is the retrievable text. `<bloburl>` is a storage pointer, so it
is stripped from every text field and surfaced in chunk metadata instead:

```json
"figures": [{"fig_id": "0001", "caption": "Illustrative GDP trend...",
             "blob_url": "https://.../p4_gdp_trend.png",
             "has_narration": true, "pages": [4]}]
```

An empty `<narration>` is handled: the caption falls back to the image
filename and `has_narration` is set to false, so un-narrated images are
findable rather than silently useless.

### Stand-ins

`make_sample_input.py` builds a `sample_input.json` in this format from the
sample PDF, and `extract_stub.py` is the older PDF-only path. Both are
throwaway — the markdown conversion and figure narration in them are invented.

## Stage order (it is load-bearing)

| # | Stage | Why here |
|---|-------|----------|
| 1 | Parse `content`, align `pages` onto it | Figures and markdown live only in `content`; page numbers only in `pages` |
| 2 | Detect boilerplate on **raw** pages | Frequency detection needs page structure |
| 3 | **Mask figures and code fences** | Before any splitter exists that could cut one |
| 4 | Clean figure bodies | A page-spanning figure trapped a page header inside it |
| 5 | Strip boilerplate | Now safe: figures are out of reach |
| 6 | Detect marker dialect | Stops a numbered TOC being read as the Q&A region |
| 7 | Segment, parse pairs | Run-length rule rejects heading false positives |
| 8 | Section the context, emit figure units | Empty list for Q&A-only docs — not a special case |
| 9 | Classify + link | Structure cues → content cues → page refs |
| 10 | Enrich (LLM) | Question decontextualisation |
| 11 | Assemble + validate | Invariants asserted at emit |

## Figure atomicity

Every `<figure>` block is replaced by an opaque one-line sentinel before any
other stage runs, and restored at emit. To the pipeline a figure is a single
indivisible word, so no splitter can cut one — correct by construction rather
than by six separate boundary checks.

`test_adversarial.py` includes a control that disables masking and asserts the
guarantees collapse: a phantom pair gets invented from narration text, and the
figure is split across two chunks with unpaired tags.

## The two text fields

- `embedding_text` — tight, question-dominant, figures reduced to captions. Index this.
- `payload_text` — document header, linked context, full figure narration. Hand this to the model.

On the sample: median 53 vs 482 tokens. You index 2.7k tokens instead of 18.3k.

## Context strategy is size-adaptive

- context ≤ 1500 tokens → one distilled card, shared by every pair, plus the specific linked excerpt
- context > 1500 tokens → selective linking only
- no context → nothing attached

## Document-level context

The whole pre-question section is also kept **verbatim, once per document**, as
a `document_context` object in the output. The card (one line per section) and
the per-unit chunks (fragments) are both lossy; this is the copy that can answer
a question needing a sentence the linker did not select.

Every chunk carries `document_context_id` to join back to it, plus
`requires_document_context` (true when the pair is not self-sufficient).

`--inline-context` decides whether that join is materialised into the payload:

| mode | what it does | qa payload total, sample doc |
|---|---|---|
| `reference` (default) | join by id at retrieval; one copy in the corpus | 18,343 tok |
| `auto` | inline the full context where `requires_document_context` | 56,632 tok |
| `all` | inline everywhere | 82,156 tok |

Inlining only ever touches `payload_text`. `embedding_text` is byte-identical
across all three modes — stamping ~1.3k shared tokens onto every vector is the
dilution the two-field split exists to prevent.

On this document `auto` triples the corpus to give 30 pairs a context most of
them only need a paragraph of, and pushes every inlined chunk past the 1024-token
cap (flagged `OVERSIZED_AFTER_CONTEXT_INLINE`). Prefer `reference` unless your
retrieval layer genuinely cannot do the join.

## Q&A-only documents

A document with no leading context takes the same code path: the context unit
list comes back empty, `context_strategy` is `none`, and every chunk is exactly
one Q&A pair. No context chunks, no `document_context`.

Pairs are located from whatever structure the document actually uses, not from
one assumed format. `detect_dialect` picks the marker family and validates it:

| dialect | example |
|---|---|
| `question_word` | `Question 3.` / `### Question 3.` / `**Question 3.**` |
| `q_number` | `Q3:` / `- Q3.` |
| `q_colon` | `Q: ...` / `A: ...` |
| `heading_question` | `### What is the capital of France?` — heading *is* the question |
| `bare_number` | `3. ...` — weakest, requires explicit answer markers |

A dialect qualifies only if its questions are followed by something answer-like:
an `Answer.`-style marker, or failing that, simply prose. That second path is
what makes marker-less documents parseable — plenty mark only their questions —
and a table of contents still fails it, because its entries have nothing between
them. `bare_number` is excluded from the prose path so a glossary of
`1. Term - definition` entries is not mistaken for a Q&A set.

When no answer marker is found, the answer is recovered from the prose following
the question and the pair is flagged `answer_inferred_no_marker` rather than
silently emitting an empty answer.

**How many anchors a dialect needs is a property of the dialect, not of the
document.** An explicit `Question 1.` marker is strong evidence on its own
(`min_hits=1`); a bare numbered line is not (`min_hits=3`, for table-of-contents
protection); a lone heading ending in `?` sits between the two (`min_hits=2`,
because an ordinary report with one rhetorical section heading is
indistinguishable from a one-pair Q&A document).

This replaced an earlier rule that gated on document *length*, requiring 3+
anchors once a document passed 40 lines. That was a bug: a long document holding
a single Q&A pair failed detection outright, produced zero pairs, and fell
through to context sectioning — a five-section document came back as six
context chunks and no Q&A chunk at all.

## Azure Function (queue trigger)

```
function_app.py        binding shim -- queue trigger, blob I/O
qa_chunker/service.py  all the logic; no Azure imports, unit-tested without the host
config/                layered JSON config + env resolution (see config/README.md)
host.json              queue extension settings, 10-min timeout
```

Message contract on `chunking-jobs`:

```json
{"doc_id": "india_ref",
 "source": {"container": "extractions", "name": "india_ref.json"}}
```

Inline payloads work too, for small documents — but queue messages cap at 64 KB,
so the blob pointer is the realistic path. Optional per-message overrides:
`output_container`, `output_prefix`, `inline_context`, `use_llm`.

Outputs land in the `chunks` container as `<doc_id>.chunks.json` and
`.chunks.jsonl`.

**Failure policy.** A malformed message or unreadable payload raises `JobError`,
which is logged and swallowed — retrying it five times against the same broken
input just burns the dequeue count. Anything else (storage outage, a blob
enqueued before its write committed, a transient API failure) propagates, so the
host retries and eventually poisons the message.

```bash
func start
```

## Enabling the LLM

In the Function, Azure OpenAI is configured through `config/` — see
[config/README.md](config/README.md). For the CLI, `OPENAI_API_KEY` still works
and `QA_CHUNKER_MODEL` overrides the model.

Either way it is used in exactly two places:

1. **Question decontextualisation** — the load-bearing one. Retrieval here is
   question-to-question, so the question is the dominant signal, and
   "Which subject is listed after GDP?" is near-unretrievable as written.
2. **Sampled parse audit** — structural checks prove markers were *found*, not
   that they were found in the right *places*.

Without a key the pipeline runs end to end on a deterministic fallback that
templates rather than understands. It is visibly weaker; `enrichment_source`
in the report says which path ran.

## Output files

`run_sample.py` writes both formats and parses each back before exiting:

| file | shape | how to read it |
|------|-------|----------------|
| `out/<doc>.chunks.json` | one JSON document with metadata + `chunks[]` | `json.load(f)` |
| `out/<doc>.chunks.jsonl` | one chunk object per line | `json.loads(line)` per line |
| `out/<doc>.summary.json` | run statistics only | `json.load(f)` |

`json.load()` on the `.jsonl` fails with `Extra data: line 2 column 1` — that is
expected, it is newline-delimited JSON, not a JSON document. Use the `.json`
file if you want a single parse.

## Known limitations

- Lexical linking is the weakest signal and occasionally attaches an
  irrelevant section (see Q12 → Culture/Glossary in the sample output).
  An embedding-based linker would fix this.
- Sibling grouping is coarse: 32 groups over 50 pairs, median size 1.
- Table detection uses markdown pipe rows when the content has them, and falls
  back to a shape heuristic (runs of short unpunctuated lines) otherwise. The
  fallback is lossy: it once shredded a flattened table into four sections
  named after its cells.
- The LLM path (both Azure OpenAI and plain OpenAI) is written and wired but has
  never run against a live API — no credentials were available. Every number in
  this README is from the deterministic fallback.
- `function_app.py` has not been run under the Functions host. Its logic lives in
  `qa_chunker/service.py` and is fully tested, but the bindings themselves,
  the blob clients, and managed-identity auth are unverified.
- `sample_input.json` is generated from a synthetic PDF and is unrealistically
  clean. Re-run against real extractor output before trusting any of this.
