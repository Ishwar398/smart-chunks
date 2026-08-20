# Problem Statement: Q&A Document Chunking

## 1. Objective

Build a Python component that converts an already-extracted document into
retrieval chunks, where **each chunk is exactly one question–answer pair**.

The component sits after text extraction and before embedding/indexing. It does
not do OCR, layout analysis, or embedding. It receives structured extractor
output and produces chunk records.

---

## 2. Input contract

A single JSON object per document:

```json
{
  "content": "Entire markdown content of the file, with <figure><narration>Image narration, if any</narration><bloburl>where the image is stored after extraction</bloburl></figure> for any images present",
  "pages": [
    { "text": "content on page", "page_number": 1 }
  ]
}
```

### Properties of the input

- **`content` is the authoritative text.** It is markdown. It is the only place
  `<figure>` blocks appear.
- **`pages` is the only place page numbers exist.** The per-page `text` does not
  contain the figure blocks and is not byte-identical to the corresponding
  region of `content` (markdown syntax, table formatting and figure blocks
  differ between the two).
- `<narration>` may be **empty** — the extractor emits `<figure>` for every
  detected image, narrated or not.
- `<bloburl>` is a storage pointer to the extracted image.

Consumers of the chunks need page numbers for traceability, so the two
representations must be reconciled.

---

## 3. Document types to support

Both types must be handled by the same component.

**Type A — context section followed by Q&A.**
One or more leading pages of prose, tables, and figures that establish shared
context, then a Q&A section. Questions in the Q&A section vary: some are fully
self-contained, some refer back to the leading context ("according to the
overview…", "what limitation does the map have?", "which page contains X?").

**Type B — Q&A only.**
No leading context at all. The document is questions and answers from the start.

There may be **any number of Q&A pairs**, from one to hundreds. Pair boundaries
must be determined from the document's own structure, not from a hard-coded
assumption about format.

---

## 4. Core requirement

**One chunk per Q&A pair, for both document types.**

- A pair is never split across chunks.
- Two pairs are never merged into one chunk.
- This holds whether or not a context section exists.

---

## 5. Hard constraints

### 5.1 Figure atomicity

A `<figure>…</figure>` block is **indivisible**. It must never open in one chunk
and close in another, and no chunk may ever contain an unbalanced figure tag.

This is harder than it looks, because a figure block must survive every stage
that splits text — page joining, header/footer removal, region segmentation,
Q&A pair parsing, section splitting, and any truncation applied when fitting a
token budget. A boundary check bolted onto the final splitter is insufficient.

Figures can appear:
- inside the leading context section,
- inside an answer,
- between a question and its answer,
- spanning a page break (opening tag on page N, closing tag on page N+1).

**Narration text is adversarial.** Real figure narration contains strings that
collide with Q&A parsing:
- a bar chart's axis labels read `Q1 Q2 Q3 Q4`,
- a narrated chart may contain a literal line like `Question 4. Which bar is tallest?`

Neither may produce a phantom Q&A pair or a split figure.

### 5.2 Blob URL handling

`<bloburl>` is a storage pointer. It must not consume tokens in text handed to
an embedding model or an LLM, but it must not be discarded either — downstream
consumers need it to render the image. It belongs in chunk metadata.

### 5.3 Page traceability

Every chunk must cite the source page(s) it came from. Where page attribution is
approximate (because alignment between `content` and `pages` failed for some
region), that must be reported, not silently guessed.

---

## 6. The central design problem: context attachment

This is the part that most needs to be got right.

For **Type B** documents there is nothing to attach — each chunk is a pair.

For **Type A** documents, some questions cannot be understood or retrieved
without the leading context, and others are entirely self-contained. The
component must decide what leading context, if any, travels with each Q&A chunk.

Three failure modes to avoid:

1. **Attach nothing.** Context-dependent questions become unanswerable and
   nearly unretrievable. "Which subject is listed after GDP?" matches nothing.
2. **Attach everything to everything.** N pairs × the full context section is
   large duplication, and if the same shared text is embedded into every chunk,
   all N vectors acquire a large common component and the discriminative signal
   is proportionally reduced.
3. **Attach a lossy summary only.** A one-line-per-section digest drops exactly
   the specific sentences the dependent questions ask about — the limitation
   notes, the definitions, the caveats.

Requirements arising from this:

- The **full leading context must be preserved somewhere**, verbatim, so that a
  question needing a sentence no heuristic selected can still be served.
- The mechanism for joining a pair to its context must be explicit (a reference,
  an inlined copy, or both) and the cost of each option should be measurable.

**Note on retrieval asymmetry:** in a Q&A corpus, the stored unit is a question
and the incoming query is also a question. Question-to-question matching behaves
differently from question-to-passage. The question text is the dominant
retrieval signal, which has implications for what text is embedded versus what
text is returned as payload.

---

## 7. Structural variability that must be handled

The component must locate Q&A pairs from document structure. It cannot assume a
single format. At minimum:

### Question marker forms

```
Question 1.  |  Question 01:  |  Q1.  |  Q1:  |  Q:  |  1.  |  1)
### Question 1.        (markdown heading)
**Question 1.**        (bold)
- Q1:                  (list item)
### What is X?         (heading IS the question, no marker word)
```

### Answer marker forms

```
Answer.  |  Answer:  |  Ans.  |  A:  |  **Answer.**  |  #### Answer:
```

...**or no answer marker at all** — some documents mark only the question and
let the following prose be the answer. This case must not produce N questions
with empty answers.

### Known traps (all observed in a real sample document)

| Trap | Why it breaks naive parsing |
|---|---|
| Numbered table of contents (`1. Overview ....... page 3`) | Matches a bare-numbered-list question pattern on every line, producing a long convincing run of false "questions" |
| Section heading `Q&A Practice Set Begins on the Next Page` | Looks like a Q&A anchor, is not |
| Chart narration with `Q1 Q2 Q3 Q4` axis labels | Matches `Q\d` question patterns |
| Chart narration containing `Question 4. Which bar is tallest?` | Matches the strongest question pattern |
| Glossary-style `1. Term — definition` list | Structurally identical to a numbered Q&A set |
| Running page header/footer repeated on every page | Pollutes chunk text if not removed; if a figure spans a page break, the header is trapped *inside* the figure |
| Flattened table (cells on separate lines) | Short capitalized lines look like a stack of headings |
| Answer wrapping across a page boundary | Breaks any parser that works page-by-page |
| Numbering restarts per section (1–10, then 1–10 again) | Breaks contiguity-based validation |
| Multiple-choice questions with `a) b) c) d)` options | Options look like list-item question markers |
| A **single** Q&A pair inside a long document | Any rule requiring a *run* of question markers to confirm a Q&A region will find no run, emit no pair, and silently reclassify the entire document as context |

### Validation of parsing

Structural checks (contiguous numbering, every question has a non-empty answer)
prove that markers were *found*. They do not prove markers were found in the
*right places*. Some independent verification of parse correctness is needed.

---

## 8. Output requirements

Per chunk, at minimum:

- stable chunk id, document id
- question text, answer text
- source page numbers
- position in the document (index, total)
- whatever context linkage the design settles on
- figure metadata for any figure in or linked to the chunk, including the blob
  URL and whether narration was present
- any parse warnings

Serialization:
- A **single JSON document** (loadable with one `json.load`) and/or **JSONL**
  (one object per line). If both are produced, do not confuse them: a `.jsonl`
  file will fail `json.load()` with `Extra data: line 2 column 1`. Files should
  end with a trailing newline.

The leading context, where it exists, must be retrievable in full from the
output — not only as fragments or a summary.

---

## 9. Runtime and deployment requirements

- **Python.**
- An LLM is available: **Azure OpenAI**, gpt-5.4-mini class. Its use should be
  justified and bounded — the design should be explicit about which stages
  genuinely need a model and which are deterministic. The component should still
  produce output if the model is unavailable, and should report which path ran.
- Deployment target: **Azure Function, queue-triggered.** Queue messages are
  capped at 64 KB, so realistic inputs arrive as a blob pointer rather than
  inline.
- Azure OpenAI connectivity lives in a **config folder**. Secrets must be
  referenced (Key Vault reference or managed identity), never embedded in
  committed files.
- Failure policy must distinguish malformed input (do not retry) from transient
  failures (retry, then poison queue).

---

## 10. Acceptance criteria

A correct implementation should satisfy all of these.

**Pair extraction**
1. Type A sample document (50 pairs, 5 context pages, 15 pages total): all 50
   pairs extracted, no phantom pairs, no merged pairs.
2. Type B document: one chunk per pair, no context artifacts emitted.
3. A document with a single Q&A pair is not discarded — **at any document
   length**. One pair in a 500-line document still yields exactly one chunk,
   and never a set of context chunks in its place.
4. A document whose questions are markdown headings and whose answers are
   unmarked prose is parsed correctly.
5. A numbered table of contents produces zero pairs.
6. Numbering that restarts per section does not corrupt pair boundaries.

**Figures**
7. No chunk ever contains an unbalanced `<figure>` tag.
8. A figure spanning a page break is emitted intact, with any page header that
   fell inside it removed.
9. Figure narration containing `Question N.` or `Q1 Q2 Q3 Q4` produces no
   phantom pairs and no split figures.
10. An unclosed `<figure>` tag is repaired and reported, never silently dropped.
11. Every figure present in the input appears in at least one chunk, or is
    explicitly recorded as intentionally omitted.
12. `<bloburl>` values appear in metadata and in no text field.
13. Empty `<narration>` is handled without producing an unusable chunk.

**Context**
14. A self-contained question ("What is the capital of India?") is not bloated
    with irrelevant context.
15. A context-dependent question ("What limitation does the map on page 1
    have?") can reach the specific text that answers it.
16. The complete leading context is recoverable from the output verbatim.
17. Content present in the context section but covered by no Q&A pair is not
    lost from the index.

**Traceability**
18. Every chunk cites source page numbers, and any approximation in page
    attribution is reported.

**Output**
19. Emitted JSON parses. Chunk ids are unique. Counts are self-consistent.

---

## 11. Reference test document

A synthetic 15-page PDF is available as a fixture:

- Pages 1–5: title, table of contents, a states/capitals table, GDP prose, a
  glossary, plus two figures (a schematic map on page 1, a GDP bar chart on
  page 4).
- Pages 6–15: exactly 50 pairs, `Question NN.` / `Answer.`, ~5 per page.
- Approximately 20 pairs are self-contained; the remainder refer to the leading
  context, and those split into two distinct kinds: ones needing actual
  *content* ("how should the GDP chart be used?") and ones about the *document
  artifact* ("which page contains the table of contents?").
- Every page carries a running header.

**Caution:** this fixture is unrealistically clean — uniform markers, exactly
one paragraph per answer, no numbering restarts, no MCQs, no OCR noise. An
implementation tuned to it will score perfectly and fail on real input. Test
against at least one genuinely messy real document.

**Caution 2:** the fixture is self-describing — several of its own answers state
what a chunker "should" do. Treat that as a hint about intent, not as the
specification.

---

## 12. Decisions the implementer must confirm with the requester

These are genuinely underdetermined and materially change the output. They
should be settled rather than assumed.

1. **What consumes these chunks?** Vector retrieval, an evaluation set, or
   fine-tuning data? "Correct" differs for each.
2. **Single-document or multi-document index?** If multi-document, questions
   about the document artifact ("which page contains the contents?") are only
   true of their own document and will mis-answer queries aimed at others.
   They need document scoping, or exclusion.
3. **Should the context section be chunked and indexed independently**, in
   addition to the Q&A chunks? If not, content covered by no question is
   dropped from the index entirely.
4. **Is a chunk size cap required?** If so, what happens when a single Q&A pair
   plus an atomic figure exceeds it — is an oversized chunk acceptable, or must
   the figure be summarized?
5. **How is context expected to reach the model at answer time** — joined by
   reference at retrieval, or physically inlined in the chunk?
6. **Is the embedded text allowed to differ from the returned payload text?**
   This significantly affects retrieval quality and corpus size.
