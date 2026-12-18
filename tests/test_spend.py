import pytest

from enterprise_qa.spend import Ledger, SpendCapExceeded


@pytest.fixture
def ledger(tmp_path):
    return Ledger(tmp_path / "nested" / "spend.jsonl", {"openai": 1.0, "anthropic": 5.0})


def spend(ledger, provider, usd):
    ledger.record(provider=provider, model="m", run="r", input_tokens=1, output_tokens=1, usd=usd)


def test_spend_is_tracked_per_provider(ledger):
    spend(ledger, "openai", 0.25)
    spend(ledger, "openai", 0.50)
    spend(ledger, "anthropic", 2.0)
    assert ledger.spent("openai") == pytest.approx(0.75)
    assert ledger.spent("anthropic") == pytest.approx(2.0)


def test_call_that_could_pass_the_cap_is_refused(ledger):
    spend(ledger, "openai", 0.75)
    ledger.check("openai", 0.25)
    with pytest.raises(SpendCapExceeded):
        ledger.check("openai", 0.26)


def test_provider_without_a_cap_is_refused(ledger):
    with pytest.raises(SpendCapExceeded):
        ledger.check("cohere", 0.01)


def test_negative_spend_is_rejected(ledger):
    with pytest.raises(ValueError):
        spend(ledger, "openai", -1)
