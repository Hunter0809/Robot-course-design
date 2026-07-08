from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile


PPTX = Path("答辩.pptx")
NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}


def slide_index(name: str) -> int:
    match = re.search(r"slide(\d+)\.xml$", name)
    return int(match.group(1)) if match else 0


def main() -> None:
    with ZipFile(PPTX) as archive:
        slides = sorted(
            [
                name
                for name in archive.namelist()
                if name.startswith("ppt/slides/slide") and name.endswith(".xml")
            ],
            key=slide_index,
        )
        for slide in slides:
            root = ET.fromstring(archive.read(slide))
            texts = [node.text.strip() for node in root.findall(".//a:t", NS) if node.text and node.text.strip()]
            if not texts:
                continue
            print(f"--- slide {slide_index(slide)} ---")
            print("\n".join(texts))


if __name__ == "__main__":
    main()
