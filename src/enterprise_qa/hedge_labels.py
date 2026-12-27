"""Hand labels for hedged answers: is the judge too strict on them? (EVALS E47, dev only)

    uv run python -m enterprise_qa.hedge_labels ANSWERS JUDGED [--rejected 18 --accepted 12]
    uv run python -m enterprise_qa.judge agree LABELS.md JUDGED   # after labelling

An answer is hedged if its own text says the matter is unconfirmed, unclear, conflicting or not
settled, and every gold document was in its context: the case E43-E46 could not fix. Which
answers count is decided from the answer text, not the judge. The judge's verdict only splits
them, so the page holds every hedged answer it rejected and a seeded sample of those it
accepted, shuffled. The page shows the question, the gold answer and our answer, and no
verdict; it asks for correctness only.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from enterprise_qa.config import load_config
from enterprise_qa.data import load_questions
from enterprise_qa.judge import load_answers
from enterprise_qa.label_page import build_page
from enterprise_qa.schemas import Answer, Question

HEDGE = re.compile(
    r"not (?:been )?confirmed|unconfirmed|unclear|conflict|no single|"
    r"not (?:clearly )?(?:settled|specified|stated|established)|"
    r"do(?:es)? not (?:settle|say|specify|state)|disagree|inconsistent|ambiguous|it is not clear",
    re.IGNORECASE,
)


def hedged(answer: Answer, question: Question) -> bool:
    shown = {c.doc_id for c in answer.context}
    return (
        not answer.abstained
        and bool(question.gold_doc_ids)
        and set(question.gold_doc_ids) <= shown
        and bool(HEDGE.search(answer.raw))
    )


def pick(
    answers: Sequence[Answer],
    questions: Mapping[str, Question],
    correct: Mapping[str, bool],
    rejected: int,
    accepted: int,
    seed: int,
) -> list[Answer]:
    """Up to `rejected` hedged answers the judge failed and `accepted` it passed, shuffled."""
    rng = random.Random(seed)
    pool = [a for a in answers if a.question_id in correct and hedged(a, questions[a.question_id])]
    failed = [a for a in pool if not correct[a.question_id]]
    passed = [a for a in pool if correct[a.question_id]]
    chosen = rng.sample(failed, min(rejected, len(failed)))
    chosen += rng.sample(passed, min(accepted, len(passed)))
    rng.shuffle(chosen)
    return chosen


def main() -> None:
    cli = argparse.ArgumentParser(description="a labelling page of hedged dev answers")
    cli.add_argument("answers", type=Path)
    cli.add_argument("judged", type=Path, help="judgements of the same answers")
    cli.add_argument("--rejected", type=int, default=18)
    cli.add_argument("--accepted", type=int, default=12)
    args = cli.parse_args()
    config = load_config()
    questions = {q.question_id: q for q in load_questions()}
    rows = (json.loads(line) for line in args.judged.read_text().splitlines() if line)
    correct = {r["question_id"]: bool(r["correct"]) for r in rows}
    answers = load_answers(args.answers, "dev")
    picked = pick(answers, questions, correct, args.rejected, args.accepted, config.split.seed)
    directory = config.paths.cache / "labelling" / "hedged"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "answers.jsonl").write_text("".join(a.model_dump_json() + "\n" for a in picked))
    page = directory / "page.html"
    page.write_text(build_page(picked, questions, 0, config.split.seed))
    n_hedged = sum(hedged(a, questions[a.question_id]) for a in answers)
    print(f"{n_hedged} hedged answers; wrote {len(picked)} to {page}")


if __name__ == "__main__":
    main()
