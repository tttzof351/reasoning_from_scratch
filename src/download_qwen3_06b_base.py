#!/usr/bin/env python3
"""Download Qwen3-0.6B-Base weights and tokenizer into the project's assets/.

Uses the filenames and primary/backup sources from Sebastian Raschka's
download_qwen3_small (Apache-2.0):
https://github.com/rasbt/reasoning-from-scratch/blob/
a788466dc85cfe8617b6c0b809ed4ab9084485de/reasoning_from_scratch/qwen3.py

Run: python3 src/download_qwen3_06b_base.py
Requires only the Python standard library, not PyTorch.
"""

import argparse
from pathlib import Path
import sys
from urllib.error import URLError
from urllib.request import urlopen


ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
FILES = ("qwen3-0.6B-base.pth", "tokenizer-base.json")
SOURCES = (
    "https://huggingface.co/rasbt/qwen3-from-scratch/resolve/main",
    "https://f001.backblazeb2.com/file/reasoning-from-scratch/qwen3-0.6B",
)


def download_file(filename: str, *, force: bool = False) -> Path:
    destination = ASSETS_DIR / filename
    temporary = destination.with_suffix(destination.suffix + ".part")
    errors = []

    for source in SOURCES:
        url = f"{source}/{filename}"
        print(f"Source: {url}", flush=True)
        try:
            with urlopen(url, timeout=60) as response:
                size = int(response.headers.get("Content-Length", 0))
                if (
                    not force
                    and size > 0
                    and destination.is_file()
                    and destination.stat().st_size == size
                ):
                    print(f"Already downloaded: {destination}")
                    return destination

                downloaded = 0
                with temporary.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                        downloaded += len(chunk)
                        progress = f"{downloaded / 1024**2:.1f} MiB"
                        if size:
                            progress += f" / {size / 1024**2:.1f} MiB ({downloaded / size:.0%})"
                        print(f"\r{filename}: {progress}", end="", flush=True)
                print()

                if downloaded == 0 or (size and downloaded != size):
                    raise OSError(f"Incomplete download: got {downloaded} bytes, expected {size}")

            temporary.replace(destination)
            print(f"Saved: {destination}")
            return destination
        except (OSError, URLError) as error:
            errors.append(f"{url}: {error}")
            print(f"\nDownload failed: {error}", file=sys.stderr)
        finally:
            temporary.unlink(missing_ok=True)

    raise RuntimeError("All download sources failed:\n" + "\n".join(errors))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="Download again even if the file size matches."
    )
    args = parser.parse_args()
    try:
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        for filename in FILES:
            download_file(filename, force=args.force)
    except (OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nDownload interrupted.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
