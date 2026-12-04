"""Verify restored assignment CSVs against the committed DVC pointers."""

import hashlib
from pathlib import Path
import yaml


def verify_dataset(pointer_path):
    pointer = Path(pointer_path)
    with pointer.open(encoding="utf-8") as handle:
        output = yaml.safe_load(handle)["outs"][0]
    dataset = pointer.parent / output["path"]
    if not dataset.is_file():
        raise FileNotFoundError(
            f"Restore the original assignment file to {dataset} before training."
        )
    digest = hashlib.md5()
    with dataset.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if dataset.stat().st_size != output["size"] or digest.hexdigest() != output["md5"]:
        raise ValueError(f"{dataset} does not match the original DVC fingerprint.")
    return dataset


if __name__ == "__main__":
    for name in ("train", "later"):
        verified = verify_dataset(f"data/raw/{name}.csv.dvc")
        print(f"Verified original dataset: {verified}")

