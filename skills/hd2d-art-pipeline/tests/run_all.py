#!/usr/bin/env python3
"""Run all offline HD-2D Art Pipeline unit tests and open-source hygiene guardrails."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest


def main() -> int:
    tests_dir = Path(__file__).resolve().parent
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(tests_dir), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
