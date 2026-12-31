import csv, hashlib, shutil, urllib.request
from pathlib import Path

with open("checksums.csv", encoding="utf-8-sig") as f:
    files = {r["name"]: r for r in csv.DictReader(f)}
for name in ("Segmentation.csv", "3d_joints.zip"):
    target = Path(name)
    src = target if target.exists() else target.with_suffix(".part")
    if not target.exists():
        with urllib.request.urlopen("https://zenodo.org/records/13305826/files/" + name, timeout=120) as response, src.open("wb") as output:
            shutil.copyfileobj(response, output)
    with src.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != files[name]["md5"]:
            raise ValueError(f"Checksum mismatch: {src}")
    if src != target:
        src.rename(target)
    print("Verified", name)
