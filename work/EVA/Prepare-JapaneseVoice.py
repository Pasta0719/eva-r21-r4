"""Install the pinned Kotoba-Whisper comparison model inside this release."""
import argparse
import hashlib
import os
from pathlib import Path

REPO = "kotoba-tech/kotoba-whisper-v2.0-faster"
REVISION = "f44edd35eaeb2274e85ac7b31fb2c6f59ff1c4bc"
FILES = {
    "config.json":"a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9",
    "model.bin":"60d2bc2e33de9d43f2745be09caefe1161acab670f6796d4a750d8d848382b36",
    "preprocessor_config.json":"7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
    "tokenizer.json":"f70c9740a90657b489cf05b0fa0605c1d497db542f11a70a8cc80a025c94c7d8",
    "vocabulary.json":"c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
}


def verified(target):
    for name, expected in FILES.items():
        path = target/name
        if not path.is_file() or path.is_symlink():
            return False
        with path.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest() != expected:
                return False
    return True


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"models"/"kotoba-ja")
    target = args.parse_args().out.resolve()
    if verified(target):
        print(target)
        return
    if target.exists() and any(path.name not in {*FILES,".cache"} for path in target.iterdir()):
        raise SystemExit("Use a folder dedicated to the Kotoba-Whisper download.")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HOME"] = str(target/".cache"/"huggingface")
    from huggingface_hub import snapshot_download
    snapshot_download(REPO,revision=REVISION,token=False,local_dir=target,allow_patterns=list(FILES),max_workers=3)
    if not verified(target):
        raise SystemExit("Japanese speech model checksum mismatch.")
    print(target)


if __name__ == "__main__":
    main()
