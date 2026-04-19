#!/usr/bin/env python3
"""CLI entry: run from repo with ``PYTHONPATH`` including this directory, e.g.
``cd MIND/alg && PYTHONPATH=. python run_cot_kd_qwen2_5_7b.py``."""

from cot_kd_qwen2_5_7b.train import main

if __name__ == "__main__":
    main()
