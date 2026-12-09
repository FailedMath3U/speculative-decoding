"""Publish the private source, run the Kaggle GPU kernel, and fetch its outputs."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "kaggle"
OUTPUT = ROOT / "kaggle_results"


def stage(directory, *, confidence_study=False, stopping_checkpoint=None):
    dataset, kernel = directory / "dataset", directory / "kernel"
    dataset.mkdir()
    kernel.mkdir()
    metadata = json.loads((KERNEL / "kernel-metadata.json").read_text())
    ref, = metadata["dataset_sources"]
    if metadata["is_private"] is not True:
        raise ValueError("Private kernel metadata required")
    sources = {ROOT / "requirements.txt", ROOT / "README.md"}
    for pattern in ("speculative/**/*.py", "tests/**/*.py", "course-report/*.py", "course-report/*.typ",
                    "kaggle/*.py", "kaggle/*.json", "scripts/*.py", "scripts/*.sh"):
        sources.update(ROOT.glob(pattern))
    archive = dataset / "source.bundle"
    with ZipFile(archive, "w") as bundle:
        for path in sorted(sources):
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Unexpected source path: {path}")
            member = ZipInfo(path.relative_to(ROOT).as_posix())
            bundle.writestr(member, path.read_bytes(), compress_type=ZIP_DEFLATED)
        if stopping_checkpoint is not None:
            if stopping_checkpoint.is_symlink() or not stopping_checkpoint.is_file():
                raise ValueError(f"Expected a checkpoint file: {stopping_checkpoint}")
            bundle.writestr(ZipInfo("stopping-checkpoint.pt"), stopping_checkpoint.read_bytes(),
                            compress_type=ZIP_DEFLATED)
    name = hashlib.sha256(archive.read_bytes()).hexdigest() + ".bundle"
    archive.rename(dataset / name)
    (dataset / "dataset-metadata.json").write_text(json.dumps({
        "id": ref, "title": "Speculative Decoding Source", "licenses": [{"name": "other"}]}))
    (kernel / "kernel-metadata.json").write_text(json.dumps(metadata))
    wrapper = (KERNEL / metadata["code_file"]).read_text()
    experiment = "train-confidence" if confidence_study else "main"
    if stopping_checkpoint is not None:
        experiment = "learned-stopping"
    (kernel / metadata["code_file"]).write_text(
        wrapper.replace("__SOURCE_BUNDLE__", name).replace("__EXPERIMENT__", experiment)
    )
    return dataset, kernel, metadata, name


def sync_dataset(api, ref, folder, name):
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
    from requests.exceptions import HTTPError

    request = ApiGetDatasetRequest()
    request.owner_slug, request.dataset_slug = ref.split("/")
    try:
        with api.build_kaggle_client() as client:
            existing = client.datasets.dataset_api_client.get_dataset(request)
    except HTTPError as exc:
        # Kaggle may hide nonexistent private slugs behind a 403. Only try creation
        # on this path. An occupied slug will fail rather than update a public dataset.
        if exc.response.status_code not in (403, 404):
            raise
        existing = None
    if existing is None:
        result = api.dataset_create_new(str(folder), public=False)
    else:
        if not existing.is_private:
            raise RuntimeError(f"Refusing to upload project code to the public dataset {ref}")
        if any(file.name == name for file in api.dataset_list_files(ref).dataset_files):
            print(f"Private dataset already contains {name[:12]}")
            return
        result = api.dataset_create_version(str(folder), "Source " + name[:12])
    if not result or result.error or result.status.lower() != "ok":
        raise RuntimeError(getattr(result, "error", None) or "Dataset upload failed")
    print(f"Waiting for private dataset {ref} to serve {name[:12]}", flush=True)
    for _ in range(120):
        try:
            state = api.dataset_status(ref).lower()
            if "error" in state or "fail" in state:
                raise RuntimeError(f"Dataset processing failed: {state}")
            if state == "ready":
                files = api.dataset_list_files(ref).dataset_files
                if any(file.name == name for file in files):
                    return
        except HTTPError as exc:
            if exc.response.status_code not in (403, 404, 429, 500, 502, 503, 504):
                raise
        time.sleep(5)
    raise TimeoutError(f"Kaggle has not made source {name[:12]} ready")


def collect(api, ref, version):
    from requests.exceptions import ConnectionError, HTTPError, Timeout

    job = f"{ref}/{version}"
    out = OUTPUT / f"v{version}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Tracking https://www.kaggle.com/code/{ref}/versions/{version}", flush=True)
    previous = None
    start = time.monotonic()
    while True:
        try:
            response = api.kernels_status(job)
        except ValueError as exc:
            if "Cannot access kernel" not in str(exc) or time.monotonic() - start > 120:
                raise
            time.sleep(10)
            continue
        except (ConnectionError, Timeout, HTTPError) as exc:
            if isinstance(exc, HTTPError) and exc.response.status_code == 404 and time.monotonic() - start < 120:
                time.sleep(10)
                continue
            if isinstance(exc, HTTPError) and exc.response.status_code not in (429, 500, 502, 503, 504):
                raise
            time.sleep(20)
            continue
        state = response.status.name
        if state != previous:
            print(state, flush=True)
            previous = state
        if state in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"):
            break
        time.sleep(20)
    (out / "kaggle-status.json").write_text(json.dumps({
        "kernel": job, "status": state, "message": response.failure_message}, indent=2) + "\n")
    api.kernels_output(job, str(out), force=True)
    marker = out / "run-status.json"
    detail = json.loads(marker.read_text()) if marker.is_file() else {}
    if state != "COMPLETE" or detail.get("status") != "complete":
        raise RuntimeError(detail.get("error") or response.failure_message or f"Run did not complete. See {out}")
    if detail.get("benchmark") == "skipped":
        json.loads((out / "results/verifier-diagnostic.json").read_text())
        print(f"FP16 verifier diagnostic finished. See {out}")
        return
    metrics = json.loads((out / "results/metrics.json").read_text())
    if metrics["settings"]["dtype"] != "float16":
        raise RuntimeError(f"Downloaded benchmark did not use float16: {out}")
    if detail.get("benchmark") == "train_confidence":
        if (metrics["settings"]["split"] != "train" or not metrics["settings"]["device"].startswith("cuda:")
                or not (out / "results/timings.csv").is_file()
                or not {"last_token", "product", "geometric_mean"} <= metrics["benchmark"].keys()):
            raise RuntimeError(f"Incomplete CUDA training-split confidence study in {out}")
    elif detail.get("benchmark") == "learned_stopping":
        if (not metrics["settings"]["device"].startswith("cuda:")
                or "learned_stopping" not in metrics["benchmark"]
                or not all((out / "results" / name).is_file() for name in ("timings.csv", "stopping_head.pt"))):
            raise RuntimeError(f"Incomplete CUDA learned stopping study in {out}")
    elif not (out / "figures/replay.svg").is_file():
        raise RuntimeError(f"Incomplete benchmark outputs in {out}")
    if not metrics["greedy_token_equivalence"]:
        print("Exact greedy agreement differed by policy. See the benchmark's exact-match counts.")
    print(f"CUDA results and logs verified in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--resume", type=int, metavar="VERSION", help="Poll and fetch an existing version.")
    actions.add_argument("--confidence-study", action="store_true", help="Time online cutoffs on the training split.")
    actions.add_argument("--learned-stopping", metavar="CHECKPOINT", type=Path,
                         help="Train a stopping head over the supplied FP16 checkpoint.")
    options = parser.parse_args()
    from kaggle import api
    if not api.get_config_value("username"):
        raise SystemExit("Authenticate with Kaggle before running this helper.")
    with tempfile.TemporaryDirectory() as tmp:
        dataset, kernel, metadata, name = stage(Path(tmp), confidence_study=options.confidence_study,
                                                stopping_checkpoint=options.learned_stopping)
        owner = api.get_config_value("username")
        ref = metadata["id"]
        dataset_ref, = metadata["dataset_sources"]
        if any(item.split("/")[0] != owner for item in (ref, dataset_ref)):
            raise SystemExit("The account does not match the owner in kaggle/kernel-metadata.json.")
        version = options.resume
        if version is None:
            sync_dataset(api, dataset_ref, dataset, name)
            pushed = api.kernels_push(str(kernel))
            if not pushed or pushed.error or pushed.invalid_dataset_sources or not pushed.version_number:
                raise RuntimeError(getattr(pushed, "error", "") or f"Kernel push failed for {ref}")
            version = pushed.version_number
    collect(api, ref, version)


if __name__ == "__main__":
    main()
