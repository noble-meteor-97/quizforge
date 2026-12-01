"""The QuizForge agent squad.

Pipeline: MaterialReader -> QuizWriter -> AnswerAuditor -> LevelChecker ->
PackPlanner, all supervised by the Governor (see governor.py).

Generation is *extractive and deterministic*: questions are template
transforms of the teacher's own sentences. No external model is consulted,
so the same lesson always produces the same pack, and every answer can be
traced back to a verbatim source sentence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was",
    "were", "be", "been", "it", "its", "this", "that", "these", "those",
    "they", "them", "their", "can", "could", "must", "should", "would",
    "may", "might", "do", "does", "did", "have", "has", "had", "from",
    "into", "with", "by", "for", "on", "at", "as", "so", "than", "then",
    "when", "which", "who", "what", "how", "why", "all", "any", "some",
    "more", "most", "other", "also", "just", "very", "during", "through",
    "about", "between", "called", "make", "makes", "made", "use", "used",
    "uses", "using", "give", "gives", "take", "takes", "found", "known",
    "way", "one", "two", "inside", "upon", "per", "via",
}

LOADED_PHRASES = [
    "obviously", "everyone knows", "of course", "just memorize",
    "stupid", "dumb", "lazy", "only smart students", "boring",
    "boys are better", "girls are better", "everyone agrees",
]


def split_sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text).strip()
    if not flat:
        return []
    parts = re.split(r"(?<=[.!?])\s+", flat)
    return [p.strip() for p in parts if p.strip()]


def norm(s: str) -> str:
    """Normalise for comparison: lowercase, single spaces, no end punct."""
    return re.sub(r"\s+", " ", s.strip().lower()).strip(".!? ")


def count_syllables(word: str) -> int:
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return 0
    groups = re.findall(r"[aeiouy]+", word)
    count = len(groups)
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def flesch_kincaid_grade(text: str) -> float:
    sentences = max(len(split_sentences(text)), 1)
    words = re.findall(r"[A-Za-z']+", text)
    if not words:
        return 0.0
    syllables = sum(count_syllables(w) for w in words)
    asl = len(words) / sentences
    asw = syllables / len(words)
    return 0.39 * asl + 11.8 * asw - 15.59


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Concept:
    term: str
    frequency: int
    sentences: list[str] = field(default_factory=list)


@dataclass
class Material:
    concepts: list[Concept]
    sentences: list[str]
    headings: list[str]
    text: str


@dataclass
class Question:
    id: str
    tier: str                 # easy | medium | hard
    kind: str                 # multiple_choice | short_answer
    subtype: str              # cloze | definition | reason
    prompt: str
    answer: str
    concept: str
    source_sentence: str
    options: list[str] = field(default_factory=list)   # MC only
    main_clause: str = ""                               # reason subtype

    def to_dict(self) -> dict:
        d = {
            "id": self.id,
            "tier": self.tier,
            "kind": self.kind,
            "subtype": self.subtype,
            "prompt": self.prompt,
            "answer": self.answer,
            "concept": self.concept,
            "source_sentence": self.source_sentence,
        }
        if self.options:
            d["options"] = list(self.options)
        return d


# ---------------------------------------------------------------------------
# 1. MaterialReader — extract key concepts from the lesson text.
# ---------------------------------------------------------------------------

class MaterialReader:
    """Frequency + heading heuristics; fully deterministic."""

    MAX_CONCEPTS = 10

    def read(self, text: str) -> Material:
        headings: list[str] = []
        body_lines: list[str] = []
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            # Heading heuristics: markdown marker, trailing colon, or a
            # short line with no sentence-ending punctuation (a title).
            is_heading = (
                line.startswith("#")
                or line.endswith(":")
                or (not line.endswith((".", "!", "?"))
                    and len(line.split()) <= 8))
            if is_heading:
                headings.append(line.lstrip("#").strip())
            else:
                body_lines.append(line)
        body = " ".join(body_lines)
        sentences = split_sentences(body)

        tokens = [t for t in re.findall(r"[a-z][a-z'-]+", body.lower())]
        content = [t for t in tokens if len(t) >= 4 and t not in STOPWORDS]

        unigram_freq: dict[str, int] = {}
        for t in content:
            unigram_freq[t] = unigram_freq.get(t, 0) + 1

        bigram_freq: dict[str, int] = {}
        words = re.findall(r"[a-z][a-z'-]+", body.lower())
        for a, b in zip(words, words[1:]):
            if (len(a) >= 3 and len(b) >= 4
                    and a not in STOPWORDS and b not in STOPWORDS):
                bg = f"{a} {b}"
                bigram_freq[bg] = bigram_freq.get(bg, 0) + 1

        # Prefer genuine multi-word terms (e.g. "carbon dioxide") first,
        # then fill with unigrams that are not part of a chosen bigram.
        chosen: list[tuple[str, int]] = []
        used_words: set[str] = set()
        bigrams = sorted(
            ((t, f) for t, f in bigram_freq.items() if f >= 2),
            key=lambda kv: (-kv[1], kv[0]))
        for term, freq in bigrams[:4]:
            chosen.append((term, freq))
            used_words.update(term.split())
        unigrams = sorted(
            ((t, f) for t, f in unigram_freq.items()
             if f >= 2 and t not in used_words),
            key=lambda kv: (-kv[1], kv[0]))
        for term, freq in unigrams:
            if len(chosen) >= self.MAX_CONCEPTS:
                break
            chosen.append((term, freq))
        if not chosen:  # very short lesson: fall back to any content word
            fallback = sorted(unigram_freq.items(),
                              key=lambda kv: (-kv[1], kv[0]))
            chosen = fallback[:self.MAX_CONCEPTS]

        concepts = []
        for term, freq in chosen:
            hits = [s for s in sentences
                    if re.search(re.escape(term), s, flags=re.IGNORECASE)]
            concepts.append(Concept(term=term, frequency=freq, sentences=hits))
        return Material(concepts=concepts, sentences=sentences,
                        headings=headings, text=body)


# ---------------------------------------------------------------------------
# 2. QuizWriter — template transforms of source sentences.
# ---------------------------------------------------------------------------

class QuizWriter:
    """Generates tiered questions extractively from the source sentences."""

    MAX_PER_TIER = {"easy": 4, "medium": 4, "hard": 5}

    def __init__(self):
        self._counter = 0

    def _next_id(self) -> str:
        self._counter += 1
        return f"q{self._counter:03d}"

    def _distractors(self, material: Material, concept: Concept) -> list[str]:
        others = [c.term for c in material.concepts if c.term != concept.term]
        if not others:
            return []
        start = material.concepts.index(concept)
        picks: list[str] = []
        for step in range(1, len(material.concepts) + 1):
            cand = material.concepts[(start + step) % len(material.concepts)]
            if cand.term != concept.term and cand.term not in picks:
                picks.append(cand.term)
            if len(picks) == 3:
                break
        return picks

    def _cloze(self, material: Material, concept: Concept,
               sentence: str) -> Question | None:
        distractors = self._distractors(material, concept)
        if len(distractors) < 3:
            return None
        prompt = re.sub(r"\b" + re.escape(concept.term) + r"\b", "_____",
                        sentence, flags=re.IGNORECASE)
        if "_____" not in prompt:
            return None
        pos = sum(ord(ch) for ch in concept.term) % 4
        options = list(distractors)
        options.insert(pos, concept.term)
        words = len(sentence.split())
        tier = "easy" if words <= 10 else "medium"
        return Question(
            id=self._next_id(), tier=tier, kind="multiple_choice",
            subtype="cloze", prompt=prompt, answer=concept.term,
            concept=concept.term, source_sentence=sentence, options=options)

    def _definition(self, concept: Concept, sentence: str) -> Question | None:
        m = re.match(r"^\s*(?:The\s+|A\s+|An\s+)?(.+?)\s+(is|are)\s+(.+?)\s*[.!?]$",
                     sentence, flags=re.IGNORECASE)
        if not m:
            return None
        subject, verb, predicate = m.group(1), m.group(2), m.group(3)
        if norm(subject) != norm(concept.term):
            return None
        answer = predicate[0].upper() + predicate[1:] + "."
        return Question(
            id=self._next_id(), tier="hard", kind="short_answer",
            subtype="definition",
            prompt=f"What {verb.lower()} {subject.strip()}?",
            answer=answer, concept=concept.term, source_sentence=sentence)

    def _reason(self, sentence: str) -> Question | None:
        parts = re.split(r"\s+because\s+", sentence, maxsplit=1,
                         flags=re.IGNORECASE)
        if len(parts) != 2:
            return None
        main, reason = parts[0].strip(), parts[1].strip().rstrip(".!?")
        if len(main.split()) < 3 or len(reason.split()) < 3:
            return None
        return Question(
            id=self._next_id(), tier="hard", kind="short_answer",
            subtype="reason",
            prompt=f'Based on the lesson, give the reason for this fact: '
                   f'"{main}."',
            answer="Because " + reason + ".",
            concept="", source_sentence=sentence, main_clause=main)

    def write(self, material: Material) -> list[Question]:
        questions: list[Question] = []
        counts = {"easy": 0, "medium": 0, "hard": 0}
        used_sentences: set[str] = set()

        # Cloze questions (easy/medium) — one per concept, shortest first.
        for concept in material.concepts:
            candidates = sorted(
                concept.sentences,
                key=lambda s: (len(s.split()), s))
            for sentence in candidates:
                if sentence in used_sentences:
                    continue
                probe = self._cloze(material, concept, sentence)
                if probe is None:
                    continue
                if counts[probe.tier] >= self.MAX_PER_TIER[probe.tier]:
                    continue
                questions.append(probe)
                counts[probe.tier] += 1
                used_sentences.add(sentence)
                break

        # Hard: definition transforms (max 3), then reason transforms (max 2).
        defs = 0
        for concept in material.concepts:
            if defs >= 3 or counts["hard"] >= self.MAX_PER_TIER["hard"]:
                break
            for sentence in concept.sentences:
                if sentence in used_sentences:
                    continue
                q = self._definition(concept, sentence)
                if q is not None:
                    questions.append(q)
                    counts["hard"] += 1
                    defs += 1
                    used_sentences.add(sentence)
                    break
        reasons = 0
        for sentence in material.sentences:
            if reasons >= 2 or counts["hard"] >= self.MAX_PER_TIER["hard"]:
                break
            if sentence in used_sentences:
                continue
            q = self._reason(sentence)
            if q is not None:
                questions.append(q)
                counts["hard"] += 1
                reasons += 1
                used_sentences.add(sentence)

        questions.sort(key=lambda q: q.id)
        return questions


# ---------------------------------------------------------------------------
# 3. AnswerAuditor — independently re-derives every answer from the source.
# ---------------------------------------------------------------------------

class AnswerAuditor:
    """Does not trust the writer: each answer is re-derived from the lesson.

    For multiple choice, every option is substituted back into the blank and
    checked against the verbatim source sentences. Exactly one option may be
    supported by the text, and it must be the marked answer. For short
    answers, the answer is re-derived from the definitional / causal
    sentence it claims to come from.
    """

    def audit(self, questions: list[Question],
              material: Material) -> dict[str, list[str]]:
        source_set = {norm(s) for s in material.sentences}
        verdicts: dict[str, list[str]] = {}
        for q in questions:
            reasons: list[str] = []
            if q.kind == "multiple_choice":
                reasons += self._audit_mc(q, source_set)
            else:
                reasons += self._audit_short(q, material)
            # Leak check: the answer must not be visible inside the prompt.
            prompt_body = q.prompt.replace("_____", " ")
            if q.answer and re.search(
                    r"\b" + re.escape(norm(q.answer)) + r"\b",
                    norm(prompt_body)):
                reasons.append("answer_leaked_in_prompt")
            verdicts[q.id] = reasons
        return verdicts

    def _audit_mc(self, q: Question, source_set: set[str]) -> list[str]:
        reasons: list[str] = []
        if len(set(q.options)) != len(q.options):
            reasons.append("duplicate_options")
        supported = []
        for option in q.options:
            candidate = q.prompt.replace("_____", option)
            if norm(candidate) in source_set:
                supported.append(option)
        if len(supported) > 1:
            reasons.append(
                "ambiguous: multiple options supported by source text: "
                + ", ".join(sorted(supported)))
        elif len(supported) == 0:
            reasons.append("unsupported: no option reproduces a source sentence")
        elif supported[0] != q.answer:
            reasons.append(
                f"answer_key_mismatch: source supports '{supported[0]}', "
                f"key says '{q.answer}'")
        return reasons

    def _audit_short(self, q: Question, material: Material) -> list[str]:
        reasons: list[str] = []
        if not q.answer.strip():
            return ["answer_missing"]
        if q.subtype == "definition":
            derived = None
            for s in material.sentences:
                m = re.match(
                    r"^\s*(?:The\s+|A\s+|An\s+)?(.+?)\s+(is|are)\s+(.+?)\s*[.!?]$",
                    s, flags=re.IGNORECASE)
                if m and norm(m.group(1)) == norm(q.concept):
                    derived = m.group(3)
                    break
            if derived is None:
                reasons.append("answer_not_in_source: no definitional sentence")
            elif norm(derived) != norm(q.answer):
                reasons.append("answer_mismatch_with_source_definition")
        elif q.subtype == "reason":
            ok = False
            for s in material.sentences:
                parts = re.split(r"\s+because\s+", s, maxsplit=1,
                                 flags=re.IGNORECASE)
                if len(parts) == 2 and norm(parts[0]) == norm(q.main_clause):
                    expected = "because " + parts[1].strip().rstrip(".!?")
                    if norm(expected) == norm(q.answer):
                        ok = True
                    break
            if not ok:
                reasons.append("answer_not_in_source: causal sentence mismatch")
        else:
            if norm(q.answer).rstrip(".") not in norm(material.text):
                reasons.append("answer_missing_from_source")
        return reasons


# ---------------------------------------------------------------------------
# 4. LevelChecker — reading level + loaded-language screen.
# ---------------------------------------------------------------------------

class LevelChecker:
    """Flags questions far outside the target grade or using loaded phrasing.

    Single-item Flesch-Kincaid estimates are noisy, so the checker only
    catches egregious mismatches: more than 2 grades above target, or more
    than 5 below it. The too-easy check is skipped for easy-tier items —
    those are *supposed* to read below grade level.
    """

    def check(self, questions: list[Question],
              target_grade: int) -> dict[str, list[str]]:
        verdicts: dict[str, list[str]] = {}
        for q in questions:
            reasons: list[str] = []
            text = q.prompt + " " + q.source_sentence + " " + q.answer
            estimate = flesch_kincaid_grade(text)
            if estimate > target_grade + 2:
                reasons.append(
                    f"reading_level_too_hard: est. grade {estimate:.1f} "
                    f"vs target {target_grade}")
            elif q.tier != "easy" and estimate < target_grade - 5:
                reasons.append(
                    f"reading_level_too_easy: est. grade {estimate:.1f} "
                    f"vs target {target_grade}")
            haystack = norm(q.prompt + " " + " ".join(q.options)
                            + " " + q.answer)
            for phrase in LOADED_PHRASES:
                if phrase in haystack:
                    reasons.append(f"loaded_language: '{phrase}'")
            verdicts[q.id] = reasons
        return verdicts


# ---------------------------------------------------------------------------
# 5. PackPlanner — assemble the final pack + remediation note.
# ---------------------------------------------------------------------------

class PackPlanner:
    """Builds the deliverable: passed questions in, flagged items remediated."""

    def assemble(self, questions: list[Question],
                 audit: dict[str, list[str]],
                 levels: dict[str, list[str]],
                 target_grade: int,
                 shield_findings: list[dict],
                 status: str) -> dict:
        passed: list[dict] = []
        remediation: list[dict] = []
        answer_key: dict[str, str] = {}
        for q in questions:
            reasons = list(audit.get(q.id, [])) + list(levels.get(q.id, []))
            if reasons:
                remediation.append({
                    "id": q.id,
                    "prompt": q.prompt,
                    "concept": q.concept,
                    "reasons": reasons,
                    "note": "Held out of the student pack — teacher review "
                            "required before use.",
                })
            else:
                passed.append(q.to_dict())
                answer_key[q.id] = q.answer
        return {
            "title": "QuizForge Quiz Pack",
            "generated_by": "QuizForge agent squad (extractive, deterministic)",
            "target_grade": target_grade,
            "status": status,
            "stats": {
                "generated": len(questions),
                "passed": len(passed),
                "flagged": len(remediation),
            },
            "questions": passed,
            "answer_key": answer_key,
            "remediation": remediation,
            "shield_findings": shield_findings,
        }
