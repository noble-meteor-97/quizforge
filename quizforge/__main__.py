"""QuizForge CLI.

Usage:
    python3 -m quizforge run sample_lesson.txt --grade 8
    python3 -m quizforge run lesson.txt --grade 5 --out build/pack \
        --budget 100 --human-override

Exit codes: 0 = exported, 2 = held for review, 3 = halted/blocked.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .pipeline import run_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quizforge",
        description="Turn raw lesson material into a governed, "
                    "classroom-ready quiz pack.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the squad on a lesson file")
    run.add_argument("lesson", help="path to the lesson text file")
    run.add_argument("--grade", type=int, default=8,
                     help="target grade level (default: 8)")
    run.add_argument("--out", default="output",
                     help="output directory (default: output/)")
    run.add_argument("--budget", type=int, default=200,
                     help="hard cap on authorised actions (default: 200)")
    run.add_argument("--human-override", action="store_true",
                     help="allow export even when items are flagged")
    run.add_argument("--stop-file", default=None,
                     help="kill-switch file: if it exists, the run halts")

    args = parser.parse_args(argv)

    if args.command == "run":
        lesson_path = Path(args.lesson)
        if not lesson_path.exists():
            print(f"error: lesson file not found: {lesson_path}",
                  file=sys.stderr)
            return 1
        lesson_text = lesson_path.read_text(encoding="utf-8")
        result = run_pipeline(
            lesson_text,
            target_grade=args.grade,
            out_dir=args.out,
            budget=args.budget,
            human_override=args.human_override,
            stop_file=args.stop_file,
        )
        stats = result["stats"]
        print(f"QuizForge run finished: {result['status']}")
        print(f"  questions generated : {stats['generated']}")
        print(f"  passed all audits   : {stats['passed']}")
        print(f"  flagged for review  : {stats['flagged']}")
        if result["shield_findings"]:
            print(f"  shield quarantined  : "
                  f"{len(result['shield_findings'])} line(s)")
        print(f"  pack  -> {result['pack_path']}")
        print(f"  audit -> {result['audit_path']}")
        if result["status"] in ("exported", "exported_with_override"):
            return 0
        if result["status"] == "held_for_review":
            return 2
        return 3
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
