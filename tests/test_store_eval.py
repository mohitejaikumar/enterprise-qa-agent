from enterprise_qa.store_eval import config_name, opensearch_body, overlap


def test_overlap_counts_shared_ids_of_the_exact_top_k():
    assert overlap(["a", "b", "x"], ["a", "b", "c"], 3) == 2 / 3
    assert overlap(["a"], [], 10) == 1.0  # nothing to find


def test_opensearch_body_uses_the_same_graph_in_both_precisions():
    fp32, fp16 = (
        opensearch_body(p)["mappings"]["properties"]["embedding"] for p in ("fp32", "fp16")
    )
    assert fp32["method"]["space_type"] == "innerproduct" and fp32["method"]["engine"] == "faiss"
    assert "encoder" not in fp32["method"]["parameters"]
    assert fp16["method"]["parameters"]["encoder"]["name"] == "sq"
    assert fp32["method"]["parameters"]["m"] == fp16["method"]["parameters"]["m"]


def test_config_names_are_distinct():
    assert config_name("pgvector", "fp16", 200, True) == "pgvector-fp16-ef200-filtered"
