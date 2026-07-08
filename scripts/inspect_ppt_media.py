from pathlib import Path
from zipfile import ZipFile

out = Path("tmp_ppt_media")
out.mkdir(exist_ok=True)

with ZipFile("答辩.pptx") as archive:
    media = [name for name in archive.namelist() if name.startswith("ppt/media/")]
    for name in media:
        target = out / Path(name).name
        target.write_bytes(archive.read(name))
        print(f"{target}\t{target.stat().st_size}")
