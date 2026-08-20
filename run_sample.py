"""Run the chunker against the sample PDF and print a human-readable report."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from qa_chunker.loader import load_extraction
from qa_chunker.pipeline import chunk_document, to_json, to_jsonl

RULE = "=" * 78


def show(report, preview: int) -> None:
    print(RULE)
    print(f"DOCUMENT   {report.doc_title}")
    print(RULE)
    print(f"  pages                 {report.page_count}")
    print(f"  figures masked        {report.figures_found}")
    print(f"  boilerplate removed   {report.boilerplate_lines_removed} lines")
    print(f"  marker dialect        {report.dialect}")
    print(f"  context region        {'yes' if report.has_context_region else 'no'}"
          f"  (~{report.context_tokens} tokens)")
    print(f"  context strategy      {report.context_strategy}")
    print(f"  Q&A pairs parsed      {len(report.pairs)}")
    print(f"  chunks emitted        {len(report.chunks)}"
          f"  ({sum(1 for c in report.chunks if c.type == 'qa_pair')} qa"
          f" + {sum(1 for c in report.chunks if c.type == 'context_unit')} context)")
    print(f"  question rewriting    {report.enrichment_source}")
    print(f"  parsed from           {report.line_source}"
          f"  (page alignment {report.page_alignment:.0%})")
    doc_ctx = report.document_context
    if doc_ctx:
        needing = sum(1 for c in report.chunks if c.requires_document_context)
        print(f"  document context      {doc_ctx.context_id}"
              f"  ({doc_ctx.token_estimate} tok verbatim,"
              f" {doc_ctx.card_token_estimate} tok card)")
        print(f"                        pages {doc_ctx.pages[0]}-{doc_ctx.pages[-1]},"
              f" {len(doc_ctx.unit_ids)} units, {len(doc_ctx.fig_ids)} figures")
        print(f"                        {needing}/{len(report.pairs)} pairs flagged as"
              f" requiring it; mode={report.inline_context}")
    else:
        print("  document context      none (Q&A-only document)")

    print("\n  dependency mix:")
    for name, count in sorted(report.dependency_counts.items(), key=lambda kv: -kv[1]):
        print(f"    {name:<20} {count}")

    print("\n  context units:")
    for unit in report.context_units:
        pages = ",".join(str(p) for p in unit.pages)
        print(f"    {unit.unit_id}  [{unit.kind:<6}] p{pages:<5} {unit.title[:52]}")

    print("\n  validation:")
    for label, items in (
        ("parse", report.parse_problems),
        ("corpus", report.corpus_problems),
        ("audit", report.audit_notes),
    ):
        if not items:
            print(f"    {label:<8} clean")
        for item in items:
            print(f"    {label:<8} {item}")

    qa = [c for c in report.chunks if c.type == "qa_pair"]
    print(f"\n{RULE}\nSAMPLE CHUNKS\n{RULE}")
    for chunk in qa[:preview]:
        print(f"\n--- {chunk.chunk_id}  [{chunk.dependency}]  group={chunk.group_id}"
              f"  pages={chunk.source_pages} ---")
        print(f"  reason        : {chunk.dependency_reason}")
        print(f"  linked ctx    : {chunk.linked_context_ids or '-'}")
        print(f"  figures       : {chunk.fig_ids or '-'}")
        print(f"  resolved Q    : {chunk.question_resolved}")
        print("  embedding_text:")
        for line in chunk.embedding_text.splitlines():
            print(f"      {line}")
        print("  payload_text:")
        for line in chunk.payload_text.splitlines():
            print(f"      {line}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="extractor JSON (.json) or a PDF via the stand-in")
    parser.add_argument("--doc-id", default="india_ref")
    parser.add_argument("--out", default="out")
    parser.add_argument("--preview", type=int, default=3)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument(
        "--inline-context",
        choices=("reference", "auto", "all"),
        default="reference",
        help="how the document-level context reaches a chunk: reference (join by id), "
             "auto (inline where needed), all (inline everywhere)",
    )
    args = parser.parse_args()

    if args.source.lower().endswith(".json"):
        doc = load_extraction(args.source, args.doc_id)
    else:
        from extract_stub import extract  # stand-in path, PDF only
        doc = extract(args.source, args.doc_id)
    report = chunk_document(
        doc, use_llm=not args.no_llm, inline_context=args.inline_context
    )
    show(report, args.preview)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = out_dir / f"{args.doc_id}.chunks.jsonl"
    json_path = out_dir / f"{args.doc_id}.chunks.json"
    jsonl_path.write_text(to_jsonl(report.chunks), encoding="utf-8")
    json_path.write_text(to_json(report), encoding="utf-8")

    summary = {
        "doc_id": report.doc_id,
        "pairs": len(report.pairs),
        "chunks": len(report.chunks),
        "context_strategy": report.context_strategy,
        "dependency_counts": report.dependency_counts,
        "parse_problems": report.parse_problems,
        "corpus_problems": report.corpus_problems,
    }
    (out_dir / f"{args.doc_id}.summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Read both files back and parse them. Writing malformed output silently is
    # the one failure a chunker must never ship, so this is not optional.
    problems = []
    try:
        doc_obj = json.loads(json_path.read_text(encoding="utf-8"))
        if len(doc_obj.get("chunks", [])) != len(report.chunks):
            problems.append("chunk count mismatch in .json")
    except Exception as exc:
        problems.append(f".json does not parse: {exc}")
    try:
        rows = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(rows) != len(report.chunks):
            problems.append("row count mismatch in .jsonl")
    except Exception as exc:
        problems.append(f".jsonl does not parse: {exc}")

    print(f"\nwrote {json_path}   (single JSON document - use json.load)")
    print(f"wrote {jsonl_path}  (one object per line - use json.loads per line)")
    for problem in problems:
        print(f"  OUTPUT ERROR: {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
