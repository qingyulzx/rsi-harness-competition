"""Restore the organizer-supplied build inputs and apply the team's changes."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def check(data, digest, name):
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"SHA-256 mismatch: {name}. Use the exact official release.")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Unpacked official B baseline root")
    parser.add_argument("--sdk", type=Path, required=True, help="Official Harness SDK 1.0.4 tar.gz")
    parser.add_argument("--version", choices=["v0.2.0", "v0.3.0", "v0.4.0", "v0.4.1", "v0.4.2", "v0.2.1", "v0.2.2", "v0.2.3", "v0.2.4"], required=True)
    args = parser.parse_args()
    target = Path(__file__).resolve().parent / "versions" / args.version
    manifest = json.loads((target / "baseline-changes.json").read_text(encoding="utf-8"))
    files = {}
    for path, spec in manifest["baselines"].items():
        data = check((args.baseline / path).read_bytes(), spec["from"], path)
        lines = data.decode("utf-8").splitlines(keepends=True)
        for start, stop, inserted in reversed(spec["changes"]):
            lines[start:stop] = inserted
        files[path] = check("".join(lines).encode("utf-8"), spec["to"], path)
    files["vendor/contest-harness-sdk-1.0.4.tar.gz"] = check(args.sdk.read_bytes(), manifest["sdk"], "SDK archive")
    with tarfile.open(args.sdk, "r:gz") as archive:
        with archive.extractfile("contest-harness-sdk-1.0.4/template/harness.py") as source:
            files["harness.py"] = check(source.read(), manifest["entrypoint"], "SDK template")
    for path, data in files.items():
        output = target / path
        if output.exists() and output.read_bytes() != data:
            raise SystemExit(f"Would overwrite a modified file: {output}")
    for path, data in files.items():
        output = target / path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)
    print(f"Verified and prepared {args.version}: {len(files)} build inputs")


if __name__ == "__main__":
    main()
