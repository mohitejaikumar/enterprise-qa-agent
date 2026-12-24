from enterprise_qa import context_precision as cp


def test_precision_at_k_divides_by_the_chunks_shown():
    labels = [False, True, True]
    assert cp.precision_at(labels, 1) == 0.0
    assert cp.precision_at(labels, 10) == 2 / 3


def test_context_precision_rewards_relevant_chunks_ranked_high():
    assert cp.average_precision([True, False, False]) == 1.0
    assert cp.average_precision([False, False, True]) == 1 / 3
    assert cp.average_precision([True, False, True]) == (1 + 2 / 3) / 2
    assert cp.average_precision([False, False]) == 0.0


def test_reciprocal_rank_of_first_relevant_chunk():
    assert cp.reciprocal_rank([False, True]) == 0.5
    assert cp.reciprocal_rank([False]) == 0.0


def test_word_overlap_needs_most_words_of_one_fact():
    gold = "The canary set MTU 1500 on gpu-node-12 after the incident."
    facts = ["The fix set MTU 1500 on gpu-node-12."]
    assert cp.fact_overlap("We set MTU 1500 on gpu-node-12 yesterday.", facts, gold)
    assert not cp.fact_overlap("The incident was on gpu-node-12.", facts, gold)


def test_relevance_verdicts_pass_the_id_check():
    from enterprise_qa import judge

    call = judge.request("gpt-6-luna", "relevance", "p", ("P1", "P2"))
    text = (
        '{"passages": [{"id": "P1", "reason": "r", "verdict": "relevant"},'
        ' {"id": "P2", "reason": "r", "verdict": "not_relevant"}]}'
    )
    out = judge.parse_output(call, text)
    assert [i.verdict for i in out.passages] == ["relevant", "not_relevant"]
