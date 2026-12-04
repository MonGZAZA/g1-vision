"""Fetch Intel's Apache-2.0 adult age/gender model; verify upstream SHA384."""
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision.commercial_assets import AGE_FILES, AGE_BASE, AGE_DIR


def main():
    AGE_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in AGE_FILES.items():
        path = AGE_DIR / name
        if path.is_file() and hashlib.sha384(path.read_bytes()).hexdigest() == expected:
            print(f"verified {name}")
            continue
        request = urllib.request.Request(AGE_BASE + name, headers={"User-Agent": "G1-Vision-Setup"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read(10 * 1024 * 1024)
        if hashlib.sha384(data).hexdigest() != expected:
            raise ValueError(f"upstream checksum mismatch: {name}")
        # Only a verified new model asset is written; existing legacy ONNX files
        # remain untouched and are never selected by the commercial estimator.
        path.write_bytes(data)
        print(f"installed {name}")
    license_url = "https://raw.githubusercontent.com/openvinotoolkit/open_model_zoo/master/LICENSE"
    with urllib.request.urlopen(license_url, timeout=30) as response:
        license_text = response.read(100000).decode("utf-8")
    if "Apache License" not in license_text or "Version 2.0" not in license_text:
        raise ValueError("unexpected model license text")
    (AGE_DIR / "LICENSE.txt").write_text(license_text, encoding="utf-8")


if __name__ == "__main__":
    main()
