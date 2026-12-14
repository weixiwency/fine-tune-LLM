"""Correct one digit in the reviewed PDF without substituting its embedded fonts.

Requires pypdf==5.9.0. The original is available at Git commit e2acd56.
The full ReportLab source has the same correction for future regeneration.
"""
import argparse
import hashlib
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import TextStringObject

ORIGINAL_SHA = "4faa86e4d9363d45b2b823c63dfb537662f1ade757c2f6a23613a988ed8911ec"


def patch(source, target):
    if hashlib.sha256(source.read_bytes()).hexdigest() != ORIGINAL_SHA:
        raise ValueError("Only the exact reviewed e2acd56 PDF can be patched")
    reader = PdfReader(source)
    writer = PdfWriter(clone_from=reader)
    if len(writer.pages) != 8:
        raise ValueError("Expected eight pages")
    page = writer.pages[1]
    stream = page.get_contents()
    matches = []
    for i, (operands, operator) in enumerate(stream.operations):
        if operator == b"Tj" and operands == [" 1 "]:
            matrix, op = stream.operations[i - 3]
            font, font_op = stream.operations[i - 2]
            if (op == b"Tm" and list(matrix) == [1, 0, 0, 1, 115, 439.4898]
                    and font_op == b"Tf" and list(font) == ["/F3+0", 11.4]):
                matches.append(i)
    if len(matches) != 1:
        raise ValueError("Expected exactly one overlap digit at the reviewed position")
    stream.operations[matches[0]][0][0] = TextStringObject(" 0 ")
    page.replace_contents(stream)
    with target.open("xb") as handle:
        writer.write(handle)
    after = PdfReader(target)
    for i in range(8):
        expected = reader.pages[i].extract_text()
        if i == 1:
            expected = expected.replace(" 1 \n", " 0 \n", 1)
        if after.pages[i].extract_text() != expected:
            raise ValueError(f"Unexpected text change on page {i + 1}")
    if after.metadata != reader.metadata:
        raise ValueError("Report metadata changed")
    print("Verified: eight pages; only page 2 overlap digit changed from 1 to 0")
    print("SHA256:", hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    patch(args.source, args.target)
