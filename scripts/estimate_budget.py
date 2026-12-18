"""Estimate API spend per project step. Prices: official pages, checked 2026-12-18.

Token counts per question are assumptions until the first pilot run replaces them with
measured usage.
"""

# USD per 1M tokens (input, output) at Batch API prices.
BATCH = {
    "haiku-5.5": (0.05, 0.25),
    "sonnet-5.5": (1.00, 5.00),
    "gpt-5.4": (1.25, 7.50),
    "gpt-6.1-terra": (0.50, 2.50),
    "gpt-6-luna": (0.05, 0.25),
}
# Tokens per question (input, output, including reasoning).
ANSWER = (9_000, 1_000)  # ~7K tokens of retrieved text, +30% for Claude's tokenizer
OFFICIAL_JUDGE = (5_600, 1_050)  # correctness + one call per answer fact (4.9 on average)
CITATION_JUDGE = (7_900, 850)  # faithfulness + citation support, re-reads the context
FULL_JUDGE = tuple(a + b for a, b in zip(OFFICIAL_JUDGE, CITATION_JUDGE, strict=True))


def cost(model: str, tokens: tuple[int, int], questions: int) -> float:
    price_in, price_out = BATCH[model]
    return questions * (tokens[0] * price_in + tokens[1] * price_out) / 1e6


def dev_run(judge: str, generator: str = "haiku-5.5", questions: int = 300) -> float:
    return cost(generator, ANSWER, questions) + cost(judge, FULL_JUDGE, questions)


def official_run(questions: int) -> float:
    return cost("haiku-5.5", ANSWER, questions) + cost("gpt-5.4", OFFICIAL_JUDGE, questions)


embed = 60 * 0.02  # 50K-document subset, text-embedding-3-small, standard price
gate_a = {
    n: sum(cost(m, FULL_JUDGE, n) for m in ("gpt-5.4", "gpt-6.1-terra", "gpt-6-luna"))
    for n in (30, 60)
}
load_test = 300 * (9_000 * 0.10 + 1_000 * 0.50) / 1e6  # live (non-batch) Haiku prices

plans = {
    "bare minimum": {
        "embeddings (one API model; rest local)": embed,
        "Gate A: judge check, 30 answers x 3 judges": gate_a[30],
        "10 dev runs (300 q, cheap judge)": 10 * dev_run("gpt-6-luna"),
        "3 phase-end test runs (200 q, cheap judge)": 3 * dev_run("gpt-6-luna", questions=200),
        "baseline + final, GPT-5.4 judge, 200 test q": 2 * official_run(200),
        "load test (300 live answers)": load_test,
    },
    "recommended": {
        "embeddings (one API model; rest local)": embed,
        "Gate A: judge check, 60 answers x 3 judges": gate_a[60],
        "15 dev runs (300 q, cheap judge)": 15 * dev_run("gpt-6-luna"),
        "4 phase-end test runs (200 q, cheap judge)": 4 * dev_run("gpt-6-luna", questions=200),
        "1 dev run with Sonnet 5.5 answers": dev_run("gpt-6-luna", "sonnet-5.5"),
        "baseline + final, GPT-5.4 judge, all 500 q": 2 * official_run(500),
        "load test (300 live answers)": load_test,
    },
}
for name, steps in plans.items():
    total = sum(steps.values())
    print(f"\n{name}")
    for step, usd in steps.items():
        print(f"  {usd:6.2f}  {step}")
    print(f"  {total:6.2f}  subtotal;  {total * 1.3:.2f} with 30% buffer")

print("\nif the cheap judge fails Gate A, each 300 q dev run costs:")
for judge in ("gpt-6-luna", "gpt-6.1-terra", "gpt-5.4"):
    print(f"  {dev_run(judge):6.2f}  {judge}")
print(f"full-corpus embedding, 616M tokens: small {616 * 0.02:.2f}, large {616 * 0.13:.2f}")
print(
    f"GPT-5.4 as answer model (as in the paper), 500 q: {cost('gpt-5.4', (7_000, 1_000), 500):.2f}"
)

# --- Plan for the agreed caps: $25 Anthropic, $15 OpenAI (2026-12-18) ---
CAPS = {"anthropic": 25.0, "openai": 15.0}
budget = {
    "openai": {
        "embeddings: text-embedding-3-small on the subset": embed,
        "Gate A: 30 answers x 3 judges": gate_a[30],
        "judge 10 dev runs (300 q, gpt-6-luna)": 10 * cost("gpt-6-luna", FULL_JUDGE, 300),
        "judge 3 phase-end test runs (200 q, gpt-6-luna)": 3 * cost("gpt-6-luna", FULL_JUDGE, 200),
        "judge the Sonnet comparison run": cost("gpt-6-luna", FULL_JUDGE, 300),
        "judge baseline + final (200 test q, gpt-5.4)": 2 * cost("gpt-5.4", OFFICIAL_JUDGE, 200),
    },
    "anthropic": {
        "answers for 10 dev runs (Haiku)": 10 * cost("haiku-5.5", ANSWER, 300),
        "answers for 3 phase-end test runs (Haiku)": 3 * cost("haiku-5.5", ANSWER, 200),
        "answers for the Sonnet comparison run": cost("sonnet-5.5", ANSWER, 300),
        "answers for baseline + final (Haiku)": 2 * cost("haiku-5.5", ANSWER, 200),
        "load test (300 live answers, Haiku)": load_test,
    },
}
print("\nplan within agreed caps")
for provider, steps in budget.items():
    total = sum(steps.values())
    print(
        f" {provider}: {total:.2f} of {CAPS[provider]:.2f}, {CAPS[provider] - total:.2f} in reserve"
    )
    for step, usd in steps.items():
        print(f"  {usd:6.2f}  {step}")
print(f"  one live Haiku answer costs {load_test / 300:.4f}")
