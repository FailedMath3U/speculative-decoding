#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
exec "${KAGGLE_PYTHON:-.kaggle-cli/bin/python}" -u scripts/kaggle_run.py "$@"
