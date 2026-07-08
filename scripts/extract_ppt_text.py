from pathlib import Path
from zipfile import ZipFile
import re
import xml.etree.ElementTree as ET


def slide_number(name: str) -> int:
    match = re.search(r"slide(\d+)\.xml", name)
    return int(match.group(1)) if match else 0


pptx = Path("答辩.pptx")
with ZipFile(pptx) as archive:
    slides = sorted(
        [
            name
            for name in archive.namelist()
            if name.startswith("ppt/slides/slide") and name.endswith(".xml")
        ],
        key=slide_number,
    )
    for index, name in enumerate(slides, 1):
        root = ET.fromstring(archive.read(name))
        texts = []
        for node in root.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}t"):
            if node.text and node.text.strip():
                texts.append(node.text.strip())
        print(f"--- slide {index} ---")
        print("\n".join(texts))
