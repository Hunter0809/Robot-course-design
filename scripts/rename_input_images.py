from __future__ import annotations

from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
INPUT_DIR = Path("pre_images/pre_images")


def main() -> None:
    files = sorted(path for path in INPUT_DIR.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    temp_paths: list[tuple[Path, Path]] = []
    for index, path in enumerate(files, start=1):
        temp_path = path.with_name(f"__renaming_{index}{path.suffix.lower()}")
        path.rename(temp_path)
        temp_paths.append((temp_path, path.with_name(f"{index}{path.suffix.lower()}")))

    for temp_path, final_path in temp_paths:
        temp_path.rename(final_path)
        print(f"{temp_path.name} -> {final_path.name}")


if __name__ == "__main__":
    main()
