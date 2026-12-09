"""Install the pinned Frontier Automated Speedrun trainer."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


REVISION = "38e258afefb1ce206dd7595aa71d7740da405742"
URL = f"https://raw.githubusercontent.com/PrimeIntellect-ai/frontier-automated-speedrun/{REVISION}/train_gpt_simple.py"
SHA256 = "219769694f76b7a58de2f59d5aa0e4390854f41030dbbb2fd3284242f7c2091e"
DESTINATION = Path(__file__).resolve().parents[1] / "baseline/train_gpt_simple.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="use a local copy instead of downloading")
    args = parser.parse_args()
    try:
        if args.source is None:
            with urlopen(URL, timeout=30) as response:
                data = response.read()
        else:
            data = args.source.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != SHA256:
            parser.exit(1, f"SHA-256 mismatch: expected {SHA256}, got {actual}\n")
        DESTINATION.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=DESTINATION.parent) as staging:
            candidate = Path(staging) / DESTINATION.name
            candidate.write_bytes(data)
            candidate.replace(DESTINATION)
    except OSError as error:
        parser.exit(1, f"Could not install baseline: {error}\n")
    print(f"Installed baseline/train_gpt_simple.py (SHA-256 {SHA256})")


if __name__ == "__main__":
    main()
