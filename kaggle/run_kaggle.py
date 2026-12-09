"""Kaggle entry point. The uploader supplies the exact source archive name."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import monotonic
import traceback
from zipfile import ZipFile

ARCHIVE = "__SOURCE_BUNDLE__"
EXPERIMENT = "__EXPERIMENT__"
WORK = Path("/kaggle/working")


def run(command, repo, log):
    print("+", *command, flush=True)
    with subprocess.Popen(command, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as child:
        for line in child.stdout:
            print(line, end="", flush=True)
            log.write(line)
        if child.wait():
            raise subprocess.CalledProcessError(child.returncode, command)


def run_benchmark(python, repo, results, log, result):
    diagnostic_path = results / "verifier-diagnostic.json"
    run([python, "-u", "-m", "speculative.diagnose", "--output", str(diagnostic_path)], repo, log)
    diagnostic = json.loads(diagnostic_path.read_text())
    attention = next((name for name, item in diagnostic.items()
                      if item["agreements"] == item["finite_scalar_outputs"] == len(item["excerpts"])), None)
    result["attention"] = attention
    if attention is None:
        result["benchmark"] = "skipped"
        message = "No FP16 verifier matched its same-backend greedy reference throughout the pilot."
        print(message, flush=True)
        log.write(message + "\n")
        return
    run([python, "-u", "-m", "speculative", "--device", "cuda", "--dtype", "float16",
         "--attention", attention, "--test-offset", "48", "--hidden-dropout", "0.5",
         "--online-stopping", "--first-confidence-length", "--greedy-aligned-traces",
         "--record-greedy-mismatches"], repo, log)
    result["benchmark"] = "complete"
    run([python, "-u", "course-report/analyze.py"], repo, log)
    shutil.copytree(repo / "course-report/figures", WORK / "figures")
    shutil.copy2(repo / "course-report/analysis.json", WORK / "analysis.json")


def main():
    started = monotonic()
    result = {"archive": ARCHIVE, "status": "error"}
    with (WORK / "run.log").open("w", buffering=1) as log:
        try:
            archive, = Path("/kaggle/input").rglob(ARCHIVE)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE.split(".")[0]:
                raise ValueError("Source archive checksum mismatch")
            with tempfile.TemporaryDirectory(dir=WORK, prefix="repo-") as tmp:
                repo = Path(tmp)
                with ZipFile(archive) as source:
                    source.extractall(repo)
                # Make all benchmark files visible to Kaggle, including partial results.
                (repo / "results").mkdir()
                results = WORK / "results"
                results.mkdir(exist_ok=True)
                (repo / "results/pythia").symlink_to(results, target_is_directory=True)
                python = sys.executable
                dependencies = [python, "-m", "pip", "install", "--disable-pip-version-check", "-r", "requirements.txt"]
                if EXPERIMENT == "train-confidence":
                    run(dependencies, repo, log)
                    run([python, "-u", "-m", "speculative.confidence_study", "--output", str(results)], repo, log)
                    result["benchmark"] = "train_confidence"
                elif EXPERIMENT == "learned-stopping":
                    run(dependencies, repo, log)
                    run([python, "-u", "-m", "speculative.learned_stopping",
                         "--checkpoint", "stopping-checkpoint.pt", "--output", str(results)], repo, log)
                    result["benchmark"] = "learned_stopping"
                else:
                    run([*dependencies, "matplotlib"], repo, log)
                    run_benchmark(python, repo, results, log, result)
            result["status"] = "complete"
        except Exception:
            # Preserve the traceback as downloadable output even for failed experiments.
            detail = traceback.format_exc()
            print(detail, flush=True)
            log.write(detail)
            result["error"] = detail.splitlines()[-1]
        finally:
            result["elapsed_seconds"] = monotonic() - started
            (WORK / "run-status.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
