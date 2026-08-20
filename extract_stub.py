"""STAND-IN EXTRACTOR -- replace this with your real extraction strategy.

This exists only so the chunker can be run end to end today. It reproduces the
input contract you described (page text with <figure>...</figure> blocks placed
in reading order) using PyMuPDF plus synthesised narration for the two images.

The narration text below is INVENTED by this stub. It is written to be
adversarial on purpose:
  * the GDP chart carries "Q1 Q2 Q3 Q4" axis labels, which is exactly the shape
    that fools a naive Q&A anchor regex;
  * the map narration contains a line that looks like a heading.
Both should be inert once the block is masked. Swap in your real narration and
the chunker behaviour should not change.
"""
from __future__ import annotations

import fitz

from qa_chunker.contracts import ExtractedDoc, ExtractedPage

FIGURE_NARRATION = {
    1: (
        '<figure id="fig-map-p1" page="1" alt="Schematic locator map of India">\n'
        "Figure 1. Schematic locator map of India.\n"
        "Map Overview And Scope\n"
        "A simplified outline of India is shown with the Himalayas labelled along the\n"
        "northern frontier, the Indian Ocean to the south, the Arabian Sea to the west\n"
        "and the Bay of Bengal to the east. New Delhi is marked with a star in the\n"
        "north. Labelled points include Mumbai, Chennai, Kolkata and Dispur.\n"
        "Note. The map is schematic and is not to scale. It is an orientation graphic\n"
        "only and is not a political, legal, or boundary reference.\n"
        "</figure>"
    ),
    4: (
        '<figure id="fig-gdp-p4" page="4" alt="Illustrative GDP trend bar chart">\n'
        "Figure 2. Illustrative GDP trend, synthetic values.\n"
        "Vertical bar chart. Y axis: GDP index, arbitrary units, 0 to 100.\n"
        "X axis quarters: Q1 Q2 Q3 Q4 across five displayed years.\n"
        "Q1. 42   Q2. 51   Q3. 58   Q4. 66\n"
        "The bars rise from left to right, indicating a broadly increasing trend.\n"
        "Legend: single series, illustrative only.\n"
        "Note. Values are rounded synthetic figures created for this test document\n"
        "and must not be cited as an official GDP series.\n"
        "</figure>"
    ),
}


def extract(path: str, doc_id: str) -> ExtractedDoc:
    pdf = fitz.open(path)
    pages: list[ExtractedPage] = []
    title = None

    for index, page in enumerate(pdf):
        page_no = index + 1
        blocks = page.get_text("blocks")  # (x0, y0, x1, y1, text, block_no, type)
        items: list[tuple[float, str]] = []
        for block in blocks:
            text = (block[4] or "").strip()
            if text:
                items.append((block[1], text))

        if page_no in FIGURE_NARRATION:
            images = page.get_images(full=True)
            y = 0.0
            if images:
                rects = page.get_image_rects(images[0][0])
                if rects:
                    y = rects[0].y0
            items.append((y, FIGURE_NARRATION[page_no]))

        items.sort(key=lambda pair: pair[0])
        page_text = "\n".join(text for _y, text in items)
        pages.append(ExtractedPage(page_no=page_no, text=page_text))

        if title is None:
            candidates = [
                ln.strip() for ln in page_text.splitlines()
                if ln.strip() and "<figure" not in ln and "</figure" not in ln
            ]
            for idx, clean in enumerate(candidates):
                if "India" in clean and 15 < len(clean) < 70 and not clean.endswith("."):
                    title = clean
                    # A wrapped title continues on the next short, unpunctuated line.
                    nxt = candidates[idx + 1] if idx + 1 < len(candidates) else ""
                    if nxt and len(nxt) < 20 and not nxt.endswith("."):
                        title = f"{clean} {nxt}"
                    break

    pdf.close()
    return ExtractedDoc(
        doc_id=doc_id,
        source_path=path,
        pages=pages,
        title=title or doc_id,
    )
