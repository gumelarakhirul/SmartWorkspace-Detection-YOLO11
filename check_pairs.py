"""Verify image and label filenames without loading images or weights."""
from pathlib import Path

root = Path(__file__).resolve().parent / "dataset"
failed = False
for split in ("train", "valid", "test"):
    folder = root / split
    images = [p.stem for p in (folder / "images").glob("*")
              if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    labels = {p.stem for p in (folder / "labels").glob("*.txt") if p.is_file()}
    keys = set(images)
    print(f"{split}: {len(images)} images, {len(labels)} labels")
    if not images or len(keys) != len(images) or keys != labels:
        failed = True
        print("Missing labels:", sorted(keys - labels)[:5])
        print("Missing images:", sorted(labels - keys)[:5])
        print("Duplicate image stems:", len(images) - len(keys))
raise SystemExit(int(failed))
