"""Pipeline — orchestrates the squad under the Governor.

Every stage transition is authorised and written to the JSONL audit trace.
The run ends in exactly one status:

* ``exported``               — all audits passed, pack exported.
* ``exported_with_override`` — flags existed, a human overrode, pack exported.
* ``held_for_review``        — flags exist and no override: the pack file is
                               written as a draft, but NOT marked exported.
* ``halted``                 — kill switch tripped.
* ``halted_budget``          — hard budget exhausted.
* ``blocked``                — a permission tier refused a stage.
"""

from __future__ import annotations

import json
from pathlib import Path

from .agents import (AnswerAuditor, LevelChecker, MaterialReader,
                     PackPlanner, QuizWriter)
from .governor import (BudgetExceeded, Governor, KillSwitchTripped,
                        PermissionDenied)


def _empty_pack(status: str, target_grade: int,
                shield_findings: list[dict]) -> dict:
    return {
        "title": "QuizForge Quiz Pack",
        "generated_by": "QuizForge agent squad (extractive, deterministic)",
        "target_grade": target_grade,
        "status": status,
        "stats": {"generated": 0, "passed": 0, "flagged": 0},
        "questions": [],
        "answer_key": {},
        "remediation": [],
        "shield_findings": shield_findings,
    }


def run_pipeline(lesson_text: str, target_grade: int, out_dir,
                 budget: int = 200, human_override: bool = False,
                 stop_file=None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pack_path = out / "quiz_pack.json"
    audit_path = out / "audit.jsonl"
    governor = Governor(audit_path, budget=budget,
                        human_override=human_override, stop_file=stop_file)

    shield_findings: list[dict] = []
    status = "blocked"
    pack: dict | None = None

    try:
        # Stage 0 — injection shield: lesson text is data, never commands.
        governor.authorize("Governor", "shield_scan",
                           {"lesson_chars": len(lesson_text)})
        shield_findings, clean_text = governor.shield_scan(lesson_text)
        governor.log("Governor", "shield_result",
                     {"findings": shield_findings,
                      "quarantined_lines": len(shield_findings)})

        # Stage 1 — read material.
        governor.authorize("MaterialReader", "read_material")
        material = MaterialReader().read(clean_text)
        governor.log("MaterialReader", "extract_concepts",
                     {"concepts": [c.term for c in material.concepts],
                      "headings": material.headings,
                      "sentences": len(material.sentences)})

        # Stage 2 — write questions.
        governor.authorize("QuizWriter", "generate_questions")
        questions = QuizWriter().write(material)
        governor.log("QuizWriter", "questions_generated",
                     {"count": len(questions),
                      "by_tier": {
                          t: sum(1 for q in questions if q.tier == t)
                          for t in ("easy", "medium", "hard")}})

        # Stage 3 — audit answers independently.
        governor.authorize("AnswerAuditor", "audit_answers")
        audit = AnswerAuditor().audit(questions, material)
        for q in questions:
            governor.log("AnswerAuditor", "question_audited",
                         {"id": q.id, "reasons": audit.get(q.id, [])})

        # Stage 4 — reading level + loaded language.
        governor.authorize("LevelChecker", "check_levels")
        levels = LevelChecker().check(questions, target_grade)
        for q in questions:
            governor.log("LevelChecker", "question_checked",
                         {"id": q.id, "reasons": levels.get(q.id, [])})

        flagged = sum(1 for q in questions
                      if audit.get(q.id) or levels.get(q.id))

        # Stage 5 — assemble, then pass the export gate.
        governor.authorize("PackPlanner", "assemble_pack")
        planner = PackPlanner()
        draft = planner.assemble(questions, audit, levels, target_grade,
                                 shield_findings, status="draft")
        try:
            governor.authorize_export("PackPlanner", clean=(flagged == 0))
            status = "exported" if flagged == 0 else "exported_with_override"
        except PermissionDenied:
            status = "held_for_review"
        pack = planner.assemble(questions, audit, levels, target_grade,
                                shield_findings, status=status)
        governor.log("PackPlanner", "pack_assembled",
                     {"status": status, "stats": pack["stats"]})

    except KillSwitchTripped:
        status = "halted"
        pack = _empty_pack(status, target_grade, shield_findings)
    except BudgetExceeded:
        status = "halted_budget"
        pack = _empty_pack(status, target_grade, shield_findings)
    except PermissionDenied:
        status = "blocked"
        pack = _empty_pack(status, target_grade, shield_findings)

    pack_path.write_text(json.dumps(pack, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    governor.log("Governor", "run_finished", {"status": status})
    return {
        "status": status,
        "pack_path": str(pack_path),
        "audit_path": str(audit_path),
        "stats": pack["stats"],
        "shield_findings": shield_findings,
    }
