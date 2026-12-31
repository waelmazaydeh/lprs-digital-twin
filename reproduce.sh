#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python python/run_rendered.py
python python/run_experiments.py
python python/run_placement.py
python python/run_review.py
python analysis/make_figures.py
python analysis/make_fig2_layouts.py
