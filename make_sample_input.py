"""Produce a sample input file in the extractor's JSON format.

STAND-IN. This exists only so the chunker can be exercised against the real
input contract before your extractor is wired in:

    {"content": "<full markdown, <figure> blocks inline>",
     "pages":   [{"text": "...", "page_number": 1}, ...]}

The markdown conversion and the figure narration are invented here. The figure
narration is deliberately adversarial: the GDP chart carries "Q1 Q2 Q3 Q4" axis
labels and a line reading "Question 4." -- both are shapes that fool a naive
Q&A anchor regex, and both must be inert once the block is masked.
"""
from __future__ import annotations

import json
from pathlib import Path

import fitz

OUT = Path("sample_input.json")
PDF = r"C:\Users\patil\Downloads\india_reference_qa_sample.pdf"

HEADINGS = {
    "India: General Reference and Q&A": 1,
    "Table of Contents": 2,
    "How to use this sample": 2,
    "States and Union Territories": 2,
    "Economy and GDP": 2,
    "Culture, Languages, and Reading Context": 2,
    "Q&A Practice Set Begins on the Next": 2,
}

TABLE_ROWS = [
    ("Region", "Example state", "Capital", "Orientation note"),
    ("North-west", "Rajasthan", "Jaipur", "Largest state by area"),
    ("West", "Maharashtra", "Mumbai", "Major economic centre"),
    ("South", "Tamil Nadu", "Chennai", "Southern coastal state"),
    ("East", "West Bengal", "Kolkata", "Eastern state"),
    ("North-east", "Assam", "Dispur", "Gateway to the north-east"),
]
TABLE_CELLS = {cell for row in TABLE_ROWS for cell in row}

FIGURES = {
    1: (
        "<figure>\n"
        "<narration>Schematic locator map of India. A simplified outline is shown with the "
        "Himalayas labelled along the northern frontier, the Indian Ocean to the south, the "
        "Arabian Sea to the west and the Bay of Bengal to the east. New Delhi is marked with a "
        "star. Labelled points include Mumbai, Chennai, Kolkata and Dispur. Note. The map is "
        "schematic and is not to scale. It is an orientation graphic only and is not a "
        "political, legal, or boundary reference.</narration>\n"
        "<bloburl>https://blob.example.net/extract/india_ref/p1_map_locator.png</bloburl>\n"
        "</figure>"
    ),
    4: (
        "<figure>\n"
        "<narration>Illustrative GDP trend, synthetic values. Vertical bar chart. Y axis: GDP "
        "index, arbitrary units, 0 to 100. X axis quarters: Q1 Q2 Q3 Q4 across five displayed "
        "years. Q1. 42   Q2. 51   Q3. 58   Q4. 66. Question 4. Which bar is tallest? The final "
        "bar is tallest. The bars rise from left to right, indicating a broadly increasing "
        "trend. Legend: single series, illustrative only. Note. Values are rounded synthetic "
        "figures created for this test document and must not be cited as an official GDP "
        "series.</narration>\n"
        "<bloburl>https://blob.example.net/extract/india_ref/p4_gdp_trend.png</bloburl>\n"
        "</figure>"
    ),
}


def to_markdown(page_no: int, raw_lines: list[str]) -> list[str]:
    out: list[str] = []
    table_done = False
    for line in raw_lines:
        text = line.strip()
        if not text:
            continue

        if text in TABLE_CELLS and page_no == 3:
            if table_done:
                continue
            header, *body = TABLE_ROWS
            rows = ["| " + " | ".join(header) + " |",
                    "|" + "|".join([" --- "] * len(header)) + "|"]
            rows += ["| " + " | ".join(row) + " |" for row in body]
            out.append("\n".join(rows))   # one contiguous block, as markdown is
            table_done = True
            continue

        level = HEADINGS.get(text)
        if level:
            out.append(f"{'#' * level} {text}")
            continue
        out.append(text)
    return out


def main() -> int:
    pdf = fitz.open(PDF)
    pages: list[dict] = []
    content_parts: list[str] = []

    for index, page in enumerate(pdf):
        page_no = index + 1
        raw_lines = page.get_text().splitlines()
        pages.append({"text": "\n".join(l for l in raw_lines if l.strip()),
                      "page_number": page_no})

        md = to_markdown(page_no, raw_lines)
        if page_no in FIGURES:
            # Figures sit after the page's opening prose, as a real extractor
            # would place them in reading order.
            insert_at = min(4, len(md))
            md = md[:insert_at] + [FIGURES[page_no]] + md[insert_at:]
        content_parts.append("\n\n".join(md))

    pdf.close()

    payload = {"content": "\n\n".join(content_parts), "pages": pages}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {OUT}")
    print(f"  content : {len(payload['content'])} chars")
    print(f"  pages   : {len(payload['pages'])}")
    print(f"  figures : {payload['content'].count('<figure')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
