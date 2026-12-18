# ruff: noqa: E501
"""Build one local HTML page for labelling answers by hand, without any judge verdict in it.

    uv run python -m enterprise_qa.label_page ANSWERS [--n 30] [--exclude IDS_FILE]

Writes page.html and the chosen answers.jsonl to data/cache/labelling/. The page's download
is a label file that `judge agree` reads.
"""

import argparse
import html
import random
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from enterprise_qa.bm25 import read_subset
from enterprise_qa.config import load_config
from enterprise_qa.data import load_questions
from enterprise_qa.judge import (
    answer_hash,
    answer_text,
    citation_pairs,
    load_answers,
    pick_for_labelling,
)  # fmt: skip
from enterprise_qa.schemas import Answer, Question

STOPWORDS = set(
    "a an and are as at be by for from has have in is it its of on or that the their they this "
    "to was were will with".split()
)
PASSAGES_SHOWN = 3


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOPWORDS


def passages(text: str) -> list[str]:
    """Paragraphs or lines of a document. Email text holds a literal \\n for its line breaks."""
    return [p.strip() for p in re.split(r"\n+", text.replace("\\n", "\n")) if p.strip()]


def closest(parts: Sequence[str], sentence: str, n: int = PASSAGES_SHOWN) -> set[int]:
    """Positions of the passages sharing the most distinct words with the sentence."""
    wanted = words(sentence)
    shared = {i: len(wanted & words(part)) for i, part in enumerate(parts)}
    ranked = sorted((i for i in shared if shared[i]), key=lambda i: (-shared[i], i))
    return set(ranked[:n])


def _document(title: str, text: str, sentence: str) -> str:
    parts = passages(text)
    near = closest(parts, sentence)
    excerpt = "".join(f"<p>{html.escape(parts[i])}</p>" for i in sorted(near))
    full = "".join(
        f"<p><mark>{html.escape(p)}</mark></p>" if i in near else f"<p>{html.escape(p)}</p>"
        for i, p in enumerate(parts)
    )
    return (
        f'<div class="doc"><b>{html.escape(title)}</b>'
        f"<div>{excerpt or '<p><i>No passage shares a word with the sentence.</i></p>'}</div>"
        f"<details><summary>Show the full document</summary>{full}</details></div>"
    )


def _choice(name: str, prompt: str) -> str:
    buttons = "".join(
        f'<button type="button" data-value="{v}">{text}</button>'
        for v, text in (("y", "Yes"), ("n", "No"), ("?", "Can't decide"))
    )
    return f'<div class="item" data-name="{name}"><span>{prompt}</span>{buttons}</div>'


def _card(
    number: int, total: int, answer: Answer, question: Question, max_citations: int,
    rng: random.Random,
) -> str:  # fmt: skip
    def block(label: str, text: str) -> str:
        return f'<h3>{label}</h3><div class="text">{html.escape(text)}</div>'

    valid = [p for p in citation_pairs(answer) if not p.problem and not answer.abstained]
    sample = {p.id for p in rng.sample(valid, min(max_citations, len(valid)))}
    chunks = {c.chunk_id: c for c in answer.context}
    citations = ""
    for pair in valid:
        if pair.id in sample:
            sentence = answer.sentences[int(pair.sentence[1:]) - 1].text
            chunk = chunks[pair.chunk_id]
            citations += (
                f'<section class="citation">{block("Sentence from our answer", sentence)}'
                f"<h3>Document it cites</h3>{_document(chunk.title, chunk.text, sentence)}"
                + _choice(pair.id, "Does this document support at least part of the sentence?")
                + "</section>"
            )
    heading = f"## {number} of {total} | {answer.question_id} | {answer_hash(answer)}"
    return (
        f'<article data-heading="{html.escape(heading)}"><h2>Answer {number} of {total}</h2>'
        + block("Question", question.question)
        + '<div class="pair"><div>'
        + block("Gold answer", question.gold_answer)
        + "</div><div>"
        + block("Our answer", answer_text(answer) or "(empty)")
        + "</div></div>"
        + _choice("correct", "Does our answer give the key information in the gold answer?")
        + citations
        + "</article>"
    )


def build_page(
    answers: Sequence[Answer], questions: Mapping[str, Question], max_citations: int, seed: int
) -> str:
    rng = random.Random(seed)
    cards = "".join(
        _card(i, len(answers), a, questions[a.question_id], max_citations, rng)
        for i, a in enumerate(answers, start=1)
    )
    store = "labels-" + "-".join(answer_hash(a)[:4] for a in answers)
    return PAGE.replace("{{store}}", store).replace("{{cards}}", cards)


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Label answers</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { color-scheme: light dark; --line: light-dark(#d5d9de, #3a4047);
  --soft: light-dark(#f4f6f8, #22262b); --accent: light-dark(#0b5cad, #7db7f2); }
body { font: 16px/1.55 system-ui, sans-serif; max-width: 60rem; margin: 0 auto;
  padding: 0 1rem 40vh; background: light-dark(#fff, #181b1f); color: light-dark(#1c2126, #e4e7ea); }
header { position: sticky; top: 0; background: inherit; padding: .75rem 0; z-index: 1;
  border-bottom: 1px solid var(--line); display: flex; gap: 1rem; align-items: center; }
header output { flex: 1; font-variant-numeric: tabular-nums; }
article { border-bottom: 2px solid var(--line); padding: 1.5rem 0; }
h2 { font-size: 1.25rem; margin: 0; } h3 { font-size: .875rem; margin: 1rem 0 .25rem; }
.text { white-space: pre-wrap; overflow-wrap: anywhere; }
.pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(18rem, 1fr)); gap: 1.5rem; }
.doc { background: var(--soft); padding: .75rem 1rem; border-radius: 6px; overflow-wrap: anywhere; }
.doc p { margin: .5rem 0; } summary { cursor: pointer; color: var(--accent); }
mark { background: light-dark(#fff0b3, #5c4a0e); color: inherit; }
.citation { margin-top: 1.5rem; padding-top: .5rem; border-top: 1px solid var(--line); }
.item { display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; margin-top: 1rem;
  padding: .75rem; border: 2px solid var(--line); border-radius: 6px; scroll-margin: 45vh; }
.item span { flex: 1 1 18rem; font-weight: 600; } .item.active { border-color: var(--accent); }
button { font: inherit; padding: .4rem .9rem; border: 1px solid var(--line); border-radius: 6px;
  background: var(--soft); color: inherit; cursor: pointer; }
button[aria-pressed=true] { background: var(--accent); color: light-dark(#fff, #10141a); }
</style></head><body>
<header><output id="progress"></output><button type="button" id="save">Download labels</button></header>
<p>Press <b>y</b>, <b>n</b> or <b>?</b> for the outlined question, or click. The arrow keys move up and
down. Your work is saved in this browser as you go.</p>
<ul><li><b>Is the answer correct?</b> Yes if it gives the key information in the gold answer and
nothing in it conflicts with the gold answer. Extra detail is fine.</li>
<li><b>Is the citation good?</b> Yes if this document alone supports at least part of the sentence
and nothing in it contradicts the sentence. Press ? if the sentence makes no claim, or only says
that something is missing.</li></ul>
{{cards}}
<script>
const key = "{{store}}", items = [...document.querySelectorAll(".item")];
const labels = JSON.parse(localStorage.getItem(key) || "{}");
const id = item => item.closest("article").dataset.heading + "#" + item.dataset.name;
let active = Math.max(0, items.findIndex(item => !labels[id(item)]));
function draw(scroll) {
  items.forEach((item, i) => {
    item.classList.toggle("active", i === active);
    item.querySelectorAll("button").forEach(b =>
      b.setAttribute("aria-pressed", labels[id(item)] === b.dataset.value));
  });
  const done = items.filter(item => labels[id(item)]).length;
  document.getElementById("progress").textContent = `${done} of ${items.length} labelled`;
  if (scroll) items[active].scrollIntoView({block: "end"});
}
function choose(i, value) {
  labels[id(items[i])] = value;
  localStorage.setItem(key, JSON.stringify(labels));
  active = Math.min(i + 1, items.length - 1);
  draw(i !== items.length - 1);
}
function labelFile() {
  return [...document.querySelectorAll("article")].map(article => [article.dataset.heading,
    ...[...article.querySelectorAll(".item")].map(item =>
      `${item.dataset.name}: ${labels[id(item)] || ""}`.trim())].join("\\n")).join("\\n\\n") + "\\n";
}
items.forEach((item, i) => item.querySelectorAll("button").forEach(b =>
  b.addEventListener("click", () => { choose(i, b.dataset.value); b.blur(); })));
document.addEventListener("keydown", event => {
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const pressed = event.key.toLowerCase();
  if (["y", "n", "?"].includes(pressed)) choose(active, pressed);
  else if (pressed === "arrowdown") active = Math.min(active + 1, items.length - 1), draw(true);
  else if (pressed === "arrowup") active = Math.max(active - 1, 0), draw(true);
  else return;
  event.preventDefault();
});
document.getElementById("save").addEventListener("click", () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([labelFile()], {type: "text/plain"}));
  link.download = "labels.md";
  link.click();
});
draw(active > 0);
</script></body></html>
"""


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser(description="Build a page for labelling dev answers by hand")
    parser.add_argument("answers", type=Path, help="JSONL file of answers")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--max-citations", type=int, default=2, help="to label per answer")
    parser.add_argument("--exclude", type=Path, metavar="FILE", help="question ids to leave out")
    args = parser.parse_args()

    questions = {q.question_id: q for q in load_questions()}
    skipped = read_subset(args.exclude) if args.exclude else set()
    answers = [a for a in load_answers(args.answers, "dev") if a.question_id not in skipped]
    picked = pick_for_labelling(answers, questions, args.n, config.split.seed)

    directory = config.paths.cache / "labelling"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "answers.jsonl").write_text("".join(a.model_dump_json() + "\n" for a in picked))
    page = directory / "page.html"
    page.write_text(build_page(picked, questions, args.max_citations, config.split.seed))
    print(f"wrote {len(picked)} answers to {page}")


if __name__ == "__main__":
    main()
