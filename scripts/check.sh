#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
py=${PYTHON:-python}
"$py" format/tools/selftest.py
"$py" -m unittest standard55_pipeline.test_source_mask_window
"$py" -m unittest discover -s tests
