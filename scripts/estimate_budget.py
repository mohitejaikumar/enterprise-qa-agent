"""Estimate the API spend that is left to plan, against the agreed caps.

Answer tokens are measured on all 300 dev questions. Judge tokens are measured with gpt-6-luna
on the 20 pilot answers and scaled to 300; other judges may use more output. (2026-12-18)
"""

from enterprise_qa.config import load_config

# Tokens per question (input, output, including reasoning), with 5 whole documents as context.
ANSWER = (13_900, 700)
OFFICIAL_JUDGE = (4_360, 450)  # correctness, and one call per answer fact
CITATION_JUDGE = (13_270, 600)  # outcome, faithfulness and citations, re-reading the context
FULL_JUDGE = (OFFICIAL_JUDGE[0] + CITATION_JUDGE[0], OFFICIAL_JUDGE[1] + CITATION_JUDGE[1])
SONNET = (2.00, 10.00)  # live price per million tokens, not yet in config.toml

config = load_config()
PRICES = config.prices


def judge(model: str, questions: int, tokens: tuple[int, int] = FULL_JUDGE) -> float:
    return questions * PRICES[model].usd(*tokens, batch=True)


def answers(questions: int) -> float:
    return questions * PRICES["claude-haiku-5-5"].usd(*ANSWER)


sonnet_answer = (ANSWER[0] * SONNET[0] + ANSWER[1] * SONNET[1]) / 1e6
plan = {
    "openai": {
        "embeddings: text-embedding-3-small on the 50K subset": 60 * 0.02,
        "Gate A: 30 answers x 3 judges": sum(judge(m, 30) for m in config.judging.candidates),
        "judge 10 dev runs (300 q, gpt-6-luna)": 10 * judge("gpt-6-luna", 300),
        "judge 3 phase-end test runs (200 q, gpt-6-luna)": 3 * judge("gpt-6-luna", 200),
        "judge the Sonnet comparison (100 q, gpt-6-luna)": judge("gpt-6-luna", 100),
        "baseline + final, official metrics (200 test q, gpt-5.4)": 2
        * judge("gpt-5.4", 200, OFFICIAL_JUDGE),
    },
    "anthropic": {
        "answers for 10 dev runs (300 q, Haiku)": 10 * answers(300),
        "answers for 3 phase-end test runs (200 q, Haiku)": 3 * answers(200),
        "answers for the Sonnet comparison (100 q)": 100 * sonnet_answer,
        "answers for baseline + final (200 test q, Haiku)": 2 * answers(200),
        "load test (300 answers, Haiku)": answers(300),
    },
}
for provider, steps in plan.items():
    total, cap = sum(steps.values()), config.spend.caps_usd[provider]
    print(f"{provider}: {total:.2f} of {cap:.2f}, {cap - total:.2f} in reserve")
    for step, usd in steps.items():
        print(f"  {usd:6.2f}  {step}")

print("\none 300-question dev run with all metrics, by judge (batch price)")
for model in config.judging.candidates:
    print(f"  {judge(model, 300):6.2f}  {model}")
