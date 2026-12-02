"""Download optional upstream probes or the pinned model checkpoints."""

import argparse
import hashlib
import json
from urllib.request import urlopen
from huggingface_hub import snapshot_download
from circuit_models import MODELS
from prepare_circuit_data import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probes", action="store_true")
    parser.add_argument("--models", nargs="+", choices=list(MODELS))
    args = parser.parse_args()
    if not args.probes and not args.models:
        parser.error("Choose --probes and/or --models")
    if args.probes:
        metadata = json.loads((ROOT / "PUBLICATION.json").read_text())[
            "optional_inputs"
        ][0]
        content = urlopen(metadata["url"], timeout=60).read()
        if hashlib.sha256(content).hexdigest() != metadata["sha256"]:
            raise RuntimeError(
                "Upstream probe checksum does not match the pinned version"
            )
        (ROOT / metadata["path"]).write_bytes(content)
        print("Downloaded and verified", metadata["path"])
    for name in args.models or []:
        repo, revision = MODELS[name]
        snapshot_download(repo_id=repo, revision=revision)
        print("Downloaded pinned checkpoint", name, revision)


if __name__ == "__main__":
    main()
