#!/usr/bin/env python3
"""RAB Codex prompt-construction consistency verification CLI (zero model calls)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    from mobilerua.evaluation.rab.prompt_parity import audit_prompt_archive

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Path to RAB Codex log zip archive")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for parity report")
    parser.add_argument("--calibration", type=Path, help="Optional G1 robot_calibration.json override")
    parser.add_argument("--group", default="eval_medium_100", help="Episode group in manifest.json")
    parser.add_argument("--model", default="gpt-6.2-sol", help="Expected model slug")
    parser.add_argument("--effort", default="medium", help="Expected reasoning effort")
    args = parser.parse_args(argv)

    summary = audit_prompt_archive(
        args.archive,
        args.output,
        calibration_path=args.calibration,
        repo_root=ROOT,
        group=args.group,
        expected_model=args.model,
        expected_effort=args.effort,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
