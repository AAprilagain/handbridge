"""Download the versioned Google Hand Landmarker model used by the Tasks adapter."""

import hashlib
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
TARGET = Path(__file__).resolve().parents[1] / "handbridge" / "assets" / "hand_landmarker.task"
EXPECTED_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if not TARGET.exists():
        temporary = TARGET.with_suffix(".download")
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
                data = response.read(16 * 1024 * 1024)
            if not 1_000_000 < len(data) < 16 * 1024 * 1024:
                raise RuntimeError("Unexpected model size")
            if hashlib.sha256(data).hexdigest() != EXPECTED_SHA256:
                raise RuntimeError("Model checksum mismatch")
            temporary.write_bytes(data)
            temporary.replace(TARGET)
        finally:
            temporary.unlink(missing_ok=True)
    digest = hashlib.sha256(TARGET.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError("Existing model checksum mismatch; move it aside and download again")
    print(f"Model: {TARGET}\nSHA256: {digest}")


if __name__ == "__main__":
    main()
