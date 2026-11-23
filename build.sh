#!/bin/sh
# 使い方: ./build.sh src/ch2_practice.py
# dist/ に配布用ノートブック、check/ に実行して結果を確かめたノートブックを作る。
set -e
name=$(basename "$1" .py)
mkdir -p dist check
uv run jupytext --to ipynb -o "dist/$name.ipynb" "$1"
cp "dist/$name.ipynb" "check/$name.ipynb"
(cd check && uv run jupyter nbconvert --to notebook --execute --inplace "$name.ipynb" --ExecutePreprocessor.timeout=1200)
