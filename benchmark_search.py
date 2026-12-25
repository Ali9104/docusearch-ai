"""Compatibility wrapper: the benchmark now lives in ``evaluation.runner``.

    python benchmark_search.py          # same as: python -m evaluation.runner --search
"""

import sys

from evaluation.runner import main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("--search")
    main()
