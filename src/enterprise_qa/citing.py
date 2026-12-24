"""Gate F: checking citations after the answer is written (EVALS E18).

    uv run python -m enterprise_qa.citing quotes ANSWERS.jsonl             # B: drop failed quotes
    uv run python -m enterprise_qa.citing verify ANSWERS.jsonl [--dry-run] # C: LLM verifier
    uv run python -m enterprise_qa.citing flags ANSWERS.jsonl JUDGED.jsonl [--verdicts FILE]

B. The answer cites with word-for-word quotes (`answering --style quotes`). The check is a
   string match, with the judge's own rule: a quote must be non-empty and occur exactly in the
   cited chunk's text. A citation that fails is removed; a sentence whose citations all fail is
   removed. Sentences without citations stay, because only a model can tell a claim from a
   lead-in. If nothing is left, the answer becomes an abstention.
C. A second model (Claude Haiku 5.5) reads each answer's sentences with the blocks they cite and
   calls each one supported, partial, unsupported or no_claim. Unsupported sentences are removed.
   Partial ones stay and would be flagged in the app.

Each command writes a new answers file next to its input, with a suffix, so the judge scores it
like any other run. `flags` scores the checks as detectors of the judge's verdicts on the
unchanged answers: how many flagged sentences the judge also found unsupported, and how many of
the judge's unsupported sentences were flagged.
"""

import argparse
import json
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from enterprise_qa.answering import Budget, call_model, connect, read_jsonl, worst_case_usd
from enterprise_qa.config import load_config
from enterprise_qa.schemas import Answer, Citation
from enterprise_qa.spend import Ledger

VERDICTS = ("supported", "partial", "unsupported", "no_claim")
VERIFY_MAX_TOKENS = 4_000

VERIFY_PROMPT = """\
You check an answer against its sources. The message holds numbered context blocks, then the
answer's sentences, each with the blocks it cites. For each sentence, read only the blocks it
cites and give one verdict:

- supported: the cited blocks state everything the sentence says.
- partial: the cited blocks support part of the sentence; something in it is not in them.
- unsupported: the cited blocks do not support the sentence, or contradict it, or it cites none.
- no_claim: the sentence states nothing checkable (a lead-in such as "The steps are:"), or only
  says that the context lacks something.

Check names, numbers, dates and who said or did what. Do not use outside knowledge.
"""

VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sentence": {"type": "integer"},
                    "verdict": {"type": "string", "enum": list(VERDICTS)},
                },
                "required": ["sentence", "verdict"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


def quote_ok(citation: Citation, chunks: Mapping[str, str]) -> bool:
    """The judge's rule: a non-empty quote found word for word in the cited chunk's text."""
    text = chunks.get(citation.chunk_id)
    quote = citation.quote or ""
    return text is not None and bool(quote.strip()) and quote in text


def drop_failed_quotes(answer: Answer) -> Answer:
    """Remove citations whose quote fails, and sentences left with none of their citations."""
    chunks = {c.chunk_id: c.text for c in answer.context}
    kept = []
    for sentence in answer.sentences:
        good = [c for c in sentence.citations if quote_ok(c, chunks)]
        if sentence.citations and not good:
            continue
        kept.append(sentence.model_copy(update={"citations": good}))
    return answer.model_copy(update={"sentences": kept, "abstained": answer.abstained or not kept})


# --- C: verifier ---


class Verdicts(BaseModel):
    question_id: str
    verdicts: list[str]  # one per sentence of the answer, in order
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    error: str = ""


def verify_request(answer: Answer, model: str, effort: str) -> dict[str, Any]:
    """Only the cited blocks are shown, under their numbers in the answer's context."""
    number = {c.chunk_id: n for n, c in enumerate(answer.context, start=1)}
    cited = sorted({number[c.chunk_id] for s in answer.sentences for c in s.citations
                    if c.chunk_id in number})  # fmt: skip
    blocks = "\n\n".join(
        f'<block number="{n}">\nTitle: {answer.context[n - 1].title}\n\n'
        f"{answer.context[n - 1].text}\n</block>"
        for n in cited
    )
    lines = []
    for i, s in enumerate(answer.sentences, start=1):
        cites = ", ".join(str(number[c.chunk_id]) for c in s.citations if c.chunk_id in number)
        lines.append(f"S{i} (cites: {cites or 'none'}): {s.text}")
    return {
        "model": model,
        "max_tokens": VERIFY_MAX_TOKENS,
        "thinking": {"type": "adaptive"},
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": VERIFY_SCHEMA},
        },
        "system": VERIFY_PROMPT,
        "messages": [{"role": "user", "content": f"{blocks}\n\nSentences:\n" + "\n".join(lines)}],
    }


def read_verdicts(reply: str, sentences: int) -> list[str]:
    data = json.loads(reply)
    found = {v["sentence"]: v["verdict"] for v in data["verdicts"]}
    if missing := [i for i in range(1, sentences + 1) if i not in found]:
        raise ValueError(f"no verdict for sentences {missing}")
    return [found[i] for i in range(1, sentences + 1)]


def read_verdict_rows(path: Path) -> dict[str, Verdicts]:
    """The last row per question, so a retried error replaces the failed one."""
    if not path.exists():
        return {}
    rows = (Verdicts.model_validate_json(line) for line in path.read_text().splitlines() if line)
    return {r.question_id: r for r in rows}


def failed_quote_sentences(answer: Answer) -> set[int]:
    """1-based numbers of sentences with at least one citation whose quote fails."""
    chunks = {c.chunk_id: c.text for c in answer.context}
    return {
        i
        for i, s in enumerate(answer.sentences, start=1)
        if any(not quote_ok(c, chunks) for c in s.citations)
    }


def verdicts_path(answers: Path) -> Path:
    return answers.with_name(f"{answers.stem}.verdicts.jsonl")


def verify_all(answers_path: Path, workers: int, dry_run: bool) -> Path:
    config = load_config()
    settings = config.answering
    price = config.prices[settings.model]
    answers = [a for a in read_jsonl(answers_path, Answer).values() if a.sentences]
    out = verdicts_path(answers_path)
    done = {v.question_id for v in read_verdict_rows(out).values() if not v.error}
    todo = [a for a in answers if a.question_id not in done]
    requests = {a.question_id: verify_request(a, settings.model, settings.effort) for a in todo}
    if dry_run:
        chars = sum(len(r["system"]) + len(r["messages"][0]["content"]) for r in requests.values())
        worst = sum(worst_case_usd(r, price) for r in requests.values())
        print(
            f"{len(todo)} of {len(answers)} answers to verify, about {chars / 2.5:,.0f} input "
            f"tokens (${price.usd(round(chars / 2.5), 0):.3f}), worst case ${worst:.2f}"
        )
        return out
    client = connect()
    budget = Budget(Ledger(config.spend.ledger, config.spend.caps_usd), settings.model, price,
                    run=f"verify {answers_path.stem}")  # fmt: skip
    lock = threading.Lock()

    def work(answer: Answer) -> None:
        request = requests[answer.question_id]
        reserved = worst_case_usd(request, price)
        budget.reserve(reserved)
        message, _ = call_model(client, request)
        usd = budget.settle(reserved, message.usage)
        reply = "".join(b.text for b in message.content if b.type == "text")
        row = Verdicts(question_id=answer.question_id, verdicts=[],
                       input_tokens=message.usage.input_tokens,
                       output_tokens=message.usage.output_tokens, usd=usd)  # fmt: skip
        try:
            if message.stop_reason != "end_turn":
                raise ValueError(f"stop reason {message.stop_reason}")
            row.verdicts = read_verdicts(reply, len(answer.sentences))
        except (ValueError, KeyError, TypeError) as e:
            row.error = str(e)
        with lock, out.open("a") as f:
            f.write(row.model_dump_json() + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, todo))
    rows = read_verdict_rows(out)
    errors = sum(bool(v.error) for v in rows.values())
    print(f"{len(rows)} answers verified, {errors} errors, "
          f"${sum(v.usd for v in rows.values()):.4f}, wrote {out}")  # fmt: skip
    return out


def drop_unsupported(answer: Answer, verdicts: Sequence[str]) -> Answer:
    kept = [s for s, v in zip(answer.sentences, verdicts, strict=True) if v != "unsupported"]
    return answer.model_copy(update={"sentences": kept, "abstained": answer.abstained or not kept})


# --- Writing variants and scoring the flags ---


def write_variant(answers_path: Path, suffix: str, change) -> Path:
    answers = read_jsonl(answers_path, Answer)
    out = answers_path.with_name(f"{answers_path.stem}-{suffix}.jsonl")
    rows = [change(a) for a in answers.values()]
    out.write_text("".join(a.model_dump_json() + "\n" for a in rows))
    changed = sum(new != old for new, old in zip(rows, answers.values(), strict=True))
    removed = sum(len(o.sentences) - len(n.sentences)
                  for n, o in zip(rows, answers.values(), strict=True))  # fmt: skip
    print(f"{out.name}: {changed} of {len(rows)} answers changed, {removed} sentences removed")
    return out


def flag_scores(
    answers: Mapping[str, Answer],
    judged: Mapping[str, Mapping[str, Any]],
    flagged: Mapping[str, set[int]],
) -> dict[str, float]:
    """Flags (1-based sentence numbers) against the judge's sentence verdicts.

    The judge marks a sentence a claim (supported or unsupported), an absence statement or
    no claim; only claims count here.
    """
    hits = flags = misses = 0
    for qid, answer in answers.items():
        rows = {int(s["id"][1:]): s for s in judged[qid]["sentences"]}
        for i in range(1, len(answer.sentences) + 1):
            verdict = rows.get(i, {}).get("verdict")
            if verdict not in ("supported", "unsupported"):
                continue
            bad, flag = verdict == "unsupported", i in flagged.get(qid, set())
            flags += flag
            hits += flag and bad
            misses += bad and not flag
    return {
        "flagged": flags,
        "judge_unsupported": hits + misses,
        "precision": hits / flags if flags else 0.0,
        "recall": hits / (hits + misses) if hits + misses else 0.0,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description="Gate F: citation checks after answering")
    commands = cli.add_subparsers(dest="command", required=True)
    quotes = commands.add_parser("quotes", help="B: drop citations whose quote fails")
    quotes.add_argument("answers", type=Path)
    verify = commands.add_parser("verify", help="C: LLM verifier, then drop unsupported")
    verify.add_argument("answers", type=Path)
    verify.add_argument("--workers", type=int, default=6)
    verify.add_argument("--dry-run", action="store_true")
    flags = commands.add_parser("flags", help="score the checks against the judge's verdicts")
    flags.add_argument("answers", type=Path)
    flags.add_argument("judged", type=Path)
    flags.add_argument("--verdicts", type=Path, help="verifier verdicts; else quote checks")
    args = cli.parse_args()

    if args.command == "quotes":
        write_variant(args.answers, "quotes-drop", drop_failed_quotes)
    elif args.command == "verify":
        out = verify_all(args.answers, args.workers, args.dry_run)
        if args.dry_run:
            return
        rows = read_verdict_rows(out)

        def change(answer: Answer) -> Answer:
            row = rows.get(answer.question_id)
            if row is None or row.error or not answer.sentences:
                return answer
            return drop_unsupported(answer, row.verdicts)

        write_variant(args.answers, "verify-drop", change)
    else:
        answers = read_jsonl(args.answers, Answer)
        judged = {
            r["question_id"]: r for r in map(json.loads, args.judged.read_text().splitlines())
        }
        flagged: dict[str, set[int]] = {}
        if args.verdicts:
            for v in read_verdict_rows(args.verdicts).values():
                flagged[v.question_id] = {i for i, x in enumerate(v.verdicts, 1)
                                          if x in ("unsupported", "partial")}  # fmt: skip
        else:
            flagged = {qid: failed_quote_sentences(a) for qid, a in answers.items()}
        print(json.dumps(flag_scores(answers, judged, flagged), indent=2))


if __name__ == "__main__":
    main()
