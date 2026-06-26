#!/usr/bin/env python3
"""Audit rapide de la base PolluxBot CDM."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pollux_data import get_data_coverage, get_system_health


def main() -> None:
    report = {
        "health": get_system_health(),
        "coverage": get_data_coverage("INT-World Cup"),
    }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
