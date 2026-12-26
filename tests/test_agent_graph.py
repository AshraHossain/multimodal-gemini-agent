"""Unit and graph tests for the bounded LangGraph multimodal agent."""

from __future__ import annotations

import pytest

from app.services import agent, atlas, embedding, gemini, visual_store


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_MOCK", "1")
    monkeypatch.setenv("ATLAS_MOCK", "1")
    atlas.reset_memory_store()
    visual_store.reset_visual_store()


@pytest.mark.unit
def test_grade_evidence_score_separates_relevant_vs_unrelated_candidates():
    assert agent.grade_evidence_score("What is Q3 revenue?", []) == (0.0, False)

    relevant = [{"doc_id": "q3.png", "text": "Q3 Revenue $4.2M +27% YoY", "score": 0.6}]
    rel_score, rel_ok = agent.grade_evidence_score(
        "What was Q3 revenue?",
        relevant,
        threshold=agent.MIN_EVIDENCE_SCORE_OFFLINE,
    )
    assert rel_ok is True
    assert rel_score >= agent.MIN_EVIDENCE_SCORE_OFFLINE

    unrelated = [{"doc_id": "cat.png", "text": "Feline anatomy diagram", "score": 0.02}]
    unrel_score, unrel_ok = agent.grade_evidence_score(
        "What was Q3 revenue?",
        unrelated,
        threshold=agent.MIN_EVIDENCE_SCORE_OFFLINE,
    )
    assert unrel_ok is False
    assert unrel_score < agent.MIN_EVIDENCE_SCORE_OFFLINE


@pytest.mark.unit
def test_verify_grounded_citations_strips_hallucinated_and_forces_abstention():
    # Valid citation preserved
    ans, cites, abstained, stripped = agent.verify_grounded_citations(
        "Q3 revenue was $4.2M [chart.png].",
        retrieved_doc_ids=["chart.png"],
        evidence_sufficient=True,
    )
    assert abstained is False
    assert cites == ["chart.png"]
    assert stripped == []
    assert "[chart.png]" in ans

    # Mixed valid + hallucinated -> strip hallucinated only
    ans2, cites2, abstained2, stripped2 = agent.verify_grounded_citations(
        "Revenue $4.2M [chart.png] and profit [fake.png].",
        retrieved_doc_ids=["chart.png"],
        evidence_sufficient=True,
    )
    assert abstained2 is False
    assert cites2 == ["chart.png"]
    assert stripped2 == ["fake.png"]
    assert "[fake.png]" not in ans2

    # All hallucinated -> force abstention
    ans3, cites3, abstained3, stripped3 = agent.verify_grounded_citations(
        "Revenue $9.9M [hallucinated.png].",
        retrieved_doc_ids=["chart.png"],
        evidence_sufficient=True,
    )
    assert abstained3 is True
    assert cites3 == []
    assert stripped3 == ["hallucinated.png"]
    assert ans3 == agent.ABSTENTION_MESSAGE

    # Post-retrieval INSUFFICIENT_EVIDENCE sentinel -> force abstention
    ans4, cites4, abstained4, stripped4 = agent.verify_grounded_citations(
        "INSUFFICIENT_EVIDENCE: EBITDA not shown in chart.",
        retrieved_doc_ids=["chart.png"],
        evidence_sufficient=True,
    )
    assert abstained4 is True
    assert cites4 == []
    assert stripped4 == []
    assert "Insufficient grounded evidence" in ans4

    # Insufficient evidence & no inline image -> force abstention
    ans5, cites5, abstained5, _ = agent.verify_grounded_citations(
        "Guessed answer",
        retrieved_doc_ids=[],
        evidence_sufficient=False,
        has_inline_image=False,
    )
    assert abstained5 is True
    assert cites5 == []
    assert ans5 == agent.ABSTENTION_MESSAGE


@pytest.mark.integration
def test_agent_happy_path_runs_visual_inspection_and_emits_trace():
    caption = "Q3 Revenue chart: $4.2M (+27% YoY)"
    atlas.store_document(caption, embedding.to_vector(caption), doc_id="q3_chart.png")
    visual_store.store_visual_asset(
        "q3_chart.png", b"\x89PNG\r\n\x1a\nQ3 Revenue $4.2M", "image/png"
    )

    resp = agent.run_multimodal_agent("What was Q3 revenue?", top_k=3)
    assert resp.abstained is False
    assert "q3_chart.png" in resp.sources
    assert "q3_chart.png" in resp.citations
    assert "q3_chart.png" in resp.visuals_inspected
    nodes = [step.node for step in resp.trace]
    assert nodes == [
        "retrieve_hybrid",
        "grade_evidence",
        "inspect_visuals",
        "synthesize_answer",
        "verify_citations",
    ]


@pytest.mark.integration
def test_agent_empty_store_abstains_without_image_and_answers_with_inline_image():
    resp_empty = agent.run_multimodal_agent("What was Q3 revenue?", top_k=3)
    assert resp_empty.abstained is True
    assert resp_empty.sources == []
    assert resp_empty.citations == []
    assert resp_empty.answer == agent.ABSTENTION_MESSAGE

    resp_empty_bytes = agent.run_multimodal_agent(
        "What was Q3 revenue?",
        top_k=3,
        image_bytes=b"",
    )
    assert resp_empty_bytes.abstained is True

    resp_img = agent.run_multimodal_agent(
        "Read this chart",
        top_k=3,
        image_bytes=b"\x89PNG\r\n\x1a\nQ3 Revenue $4.2M",
    )
    assert resp_img.abstained is False
    assert "inline_query_image" in resp_img.citations


@pytest.mark.integration
def test_agent_bounded_rewrite_loop_stops_at_max_rewrites():
    caption = "Botanical fern taxonomy guide"
    atlas.store_document(caption, embedding.to_vector(caption), doc_id="fern.png")

    resp = agent.run_multimodal_agent(
        "What was Q3 EBITDA margin?",
        top_k=2,
        budget=agent.AgentBudget(max_rewrites=2),
    )
    assert resp.abstained is True
    assert resp.rewrites_used == 2
    retrieve_steps = [s for s in resp.trace if s.node == "retrieve_hybrid"]
    assert len(retrieve_steps) == 3


@pytest.mark.integration
def test_agent_non_critical_node_failures_degrade_gracefully(monkeypatch: pytest.MonkeyPatch):
    caption = "Q3 Revenue chart: $4.2M"
    atlas.store_document(caption, embedding.to_vector(caption), doc_id="q3_chart.png")
    visual_store.store_visual_asset("q3_chart.png", b"\x89PNGbytes", "image/png")

    def boom_visuals(*args: object, **kwargs: object) -> dict[str, str]:
        raise RuntimeError("vision endpoint blip")

    monkeypatch.setattr(gemini, "inspect_visuals", boom_visuals)
    resp = agent.run_multimodal_agent("What was Q3 revenue?", top_k=2)
    assert resp.abstained is False
    assert resp.visuals_inspected == []
    assert any(s.node == "inspect_visuals" and "degraded" in s.detail for s in resp.trace)


@pytest.mark.integration
def test_agent_wall_clock_budget_exceeded_abstains_gracefully():
    caption = "Q3 Revenue chart: $4.2M"
    atlas.store_document(caption, embedding.to_vector(caption), doc_id="q3_chart.png")

    resp = agent.run_multimodal_agent(
        "What was Q3 revenue?",
        budget=agent.AgentBudget(wall_clock_timeout_s=0.0),
    )
    assert resp.abstained is True
    assert any("budget_exceeded" in s.detail for s in resp.trace)


@pytest.mark.integration
def test_agent_terminal_synthesis_errors_raise_typed_exceptions(monkeypatch: pytest.MonkeyPatch):
    caption = "Q3 Revenue chart: $4.2M"
    atlas.store_document(caption, embedding.to_vector(caption), doc_id="q3_chart.png")

    def raise_timeout(*args: object, **kwargs: object) -> str:
        raise TimeoutError("deadline exceeded")

    monkeypatch.setattr(gemini, "answer", raise_timeout)
    with pytest.raises(agent.AgentTimeoutError):
        agent.run_multimodal_agent("What was Q3 revenue?")

    def raise_provider(*args: object, **kwargs: object) -> str:
        raise RuntimeError("upstream 503")

    monkeypatch.setattr(gemini, "answer", raise_provider)
    with pytest.raises(agent.AgentProviderError):
        agent.run_multimodal_agent("What was Q3 revenue?")
