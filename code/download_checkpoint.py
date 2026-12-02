"""Download checkpoint shards in verified HTTP ranges, with optional partial recovery."""

import argparse
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE
from huggingface_hub.utils import build_hf_headers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--chunk-mib", type=int, default=16)
    parser.add_argument("--resume-existing", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_mib < 1:
        parser.error("workers and chunk-mib must be positive")
    snapshot_download(
        args.repo,
        revision=args.revision,
        allow_patterns=["*.json", "*.model", "*.jinja", "head.safetensors"],
    )
    root = Path(HF_HUB_CACHE) / ("models--" + args.repo.replace("/", "--"))
    files = [
        file
        for file in HfApi()
        .model_info(args.repo, revision=args.revision, files_metadata=True)
        .siblings
        if file.rfilename.startswith("model-")
        and file.rfilename.endswith(".safetensors")
    ]
    headers = build_hf_headers(token=True)
    tasks, handles = [], {}
    chunk_size = args.chunk_mib * 1024 * 1024
    for file in files:
        destination = root / "blobs" / file.lfs.sha256
        if destination.exists() and destination.stat().st_size == file.size:
            continue
        temporary = destination.with_suffix(".ranged")
        descriptor = os.open(temporary, os.O_RDWR | os.O_CREAT, 0o644)
        os.ftruncate(descriptor, file.size)
        handles[file.rfilename] = (descriptor, temporary, destination)
        for start in range(0, file.size, chunk_size):
            end = min(start + chunk_size, file.size)
            if (
                args.resume_existing
                and any(os.pread(descriptor, 128, start))
                and any(os.pread(descriptor, 128, end - 128))
            ):
                continue
            tasks.append((file, start, end - 1))

    def download(task):
        file, start, end = task
        url = f"https://huggingface.co/{args.repo}/resolve/{args.revision}/{file.rfilename}"
        for attempt in range(5):
            try:
                request_headers = dict(headers, Range=f"bytes={start}-{end}")
                began = time.monotonic()
                with requests.get(
                    url,
                    params={
                        "download": "true",
                        "ctpart": start,
                        "ctnonce": time.time_ns(),
                    },
                    headers=request_headers,
                    stream=True,
                    timeout=(10, 10),
                ) as response:
                    if (
                        response.status_code != 206
                        or response.headers.get("Content-Range")
                        != f"bytes {start}-{end}/{file.size}"
                    ):
                        raise RuntimeError(
                            f"Unexpected range status {response.status_code}"
                        )
                    content = bytearray()
                    for block in response.iter_content(256 * 1024):
                        content.extend(block)
                        if time.monotonic() - began > 40:
                            raise TimeoutError("Range transfer deadline exceeded")
                    if len(content) != end - start + 1:
                        raise RuntimeError("Incomplete byte range")
                    position = start
                    while content:
                        written = os.pwrite(
                            handles[file.rfilename][0], content, position
                        )
                        position += written
                        del content[:written]
                return end - start + 1
            except Exception as error:
                if attempt == 4:
                    raise RuntimeError(
                        f"{file.rfilename}, range {start}: {type(error).__name__}"
                    ) from None
                time.sleep(min(attempt + 1, 3))

    began = time.monotonic()
    finished = 0
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(download, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), 1):
                finished += future.result()
                if index % 25 == 0 or index == len(tasks):
                    print(
                        f"{index}/{len(tasks)} chunks, {finished/1024**3:.2f} GiB in {time.monotonic()-began:.0f}s",
                        flush=True,
                    )
    finally:
        for descriptor, _, _ in handles.values():
            os.close(descriptor)
    for file in files:
        destination = root / "blobs" / file.lfs.sha256
        if file.rfilename in handles:
            _, temporary, destination = handles[file.rfilename]
            with temporary.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != file.lfs.sha256:
                raise RuntimeError(
                    "Checksum mismatch. Retry this shard without --resume-existing: "
                    + file.rfilename
                )
            temporary.replace(destination)
        link = root / "snapshots" / args.revision / file.rfilename
        if not link.exists():
            link.symlink_to(Path("../../blobs") / file.lfs.sha256)
        print("Verified", file.rfilename, flush=True)
    print("Download completed", flush=True)


if __name__ == "__main__":
    main()
