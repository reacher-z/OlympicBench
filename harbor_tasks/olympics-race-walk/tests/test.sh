#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 -I -B -u /tests/grade.py
