from enterprise_qa.full_corpus import STAGES, gold_stages


def test_gold_stages_follow_the_ranking_layout() -> None:
    # 100 reranked chunks (docs r0..r99), then the fused tail (docs t0..t9)
    ranked = [f"r{i}#0" for i in range(100)] + [f"t{i}#0" for i in range(10)]
    assert gold_stages(ranked, ("r3", "r50", "t2", "missing")) == list(STAGES)


def test_documents_count_once_in_first_seen_order() -> None:
    # two chunks of one document take one of the ten document slots
    ranked = ["a#0", "a#1"] + [f"d{i}#0" for i in range(9)] + ["late#0"]
    assert gold_stages(ranked, ("d8", "late")) == [STAGES[0], STAGES[1]]
