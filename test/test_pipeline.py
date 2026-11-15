
import pytest

import app.pipeline as pipeline


# --------------------------------------------------
# SAMPLE RETRIEVED EVIDENCE
# --------------------------------------------------

@pytest.fixture
def sample_chunks():
    return [
        {
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
            "page_number": 5,
            "faiss_id": 1,
            "score": 0.85,
            "text": "Machine learning is a branch of AI that learns from data.",
        },
        {
            "document_id": "doc-1",
            "chunk_id": "chunk-2",
            "page_number": 11,
            "faiss_id": 2,
            "score": 0.78,
            "text": "Machine learning algorithms identify patterns in data.",
        },
    ]


@pytest.fixture
def sample_evidence_verification():
    return {
        "model": "cross-encoder/nli-deberta-v3-base",
        "threshold": 0.70,
        "total_claims": 1,
        "supported_count": 1,
        "contradicted_count": 0,
        "not_supported_count": 0,
        "claims": [
            {
                "claim": "Machine learning learns from data.",
                "status": "supported",
                "score": 0.95,
                "evidence": {
                    "document_id": "doc-1",
                    "chunk_id": "chunk-1",
                    "page_number": 5,
                },
            }
        ],
    }


@pytest.fixture
def empty_evidence_verification():
    return {
        "model": "cross-encoder/nli-deberta-v3-base",
        "threshold": 0.70,
        "total_claims": 0,
        "supported_count": 0,
        "contradicted_count": 0,
        "not_supported_count": 0,
        "claims": [],
    }


# --------------------------------------------------
# INTEGRATION TESTS
# --------------------------------------------------

def test_pipeline_with_valid_citations(
    monkeypatch,
    sample_chunks,
    sample_evidence_verification,
):
    """Test successful citation and evidence validation."""

    monkeypatch.setattr(
        pipeline,
        "retrieve",
        lambda *args, **kwargs: sample_chunks,
    )

    monkeypatch.setattr(
        pipeline,
        "generate_response",
        lambda *args, **kwargs: (
            "Machine learning learns from data. [Source 1, Page 5]"
        ),
    )

    monkeypatch.setattr(
        pipeline,
        "verify_claims",
        lambda *args, **kwargs: sample_evidence_verification,
    )

    result = pipeline.answer_question("What is machine learning?")

    assert "answer" in result
    assert "sources" in result
    assert "citation_validation" in result
    assert "evidence_verification" in result

    assert result["citation_validation"]["valid_count"] == 1
    assert result["citation_validation"]["invalid_count"] == 0

    assert result["evidence_verification"]["supported_count"] == 1
    assert result["evidence_verification"]["contradicted_count"] == 0

    assert len(result["sources"]) == 2


def test_pipeline_with_invalid_citation(
    monkeypatch,
    sample_chunks,
    sample_evidence_verification,
):
    """Test detection of an incorrect page citation."""

    monkeypatch.setattr(
        pipeline,
        "retrieve",
        lambda *args, **kwargs: sample_chunks,
    )

    monkeypatch.setattr(
        pipeline,
        "generate_response",
        lambda *args, **kwargs: (
            "Machine learning learns from data. [Source 1, Page 99]"
        ),
    )

    monkeypatch.setattr(
        pipeline,
        "verify_claims",
        lambda *args, **kwargs: sample_evidence_verification,
    )

    result = pipeline.answer_question("What is machine learning?")

    validation = result["citation_validation"]

    assert validation["has_citations"] is True
    assert validation["total_citations"] == 1
    assert validation["valid_count"] == 0
    assert validation["invalid_count"] == 1

    # Semantic support and citation correctness are independent.
    assert result["evidence_verification"]["supported_count"] == 1


def test_pipeline_without_retrieved_evidence(
    monkeypatch,
    empty_evidence_verification,
):
    """Test pipeline behavior when retrieval returns no chunks."""

    monkeypatch.setattr(
        pipeline,
        "retrieve",
        lambda *args, **kwargs: [],
    )

    def unexpected_generation(*args, **kwargs):
        pytest.fail("LLM generation should not run without evidence.")

    monkeypatch.setattr(
        pipeline,
        "generate_response",
        unexpected_generation,
    )

    monkeypatch.setattr(
        pipeline,
        "verify_claims",
        lambda *args, **kwargs: empty_evidence_verification,
    )

    result = pipeline.answer_question("What is machine learning?")

    assert result["sources"] == []
    assert "could not find relevant evidence" in result["answer"].lower()

    assert result["citation_validation"]["has_citations"] is False
    assert result["citation_validation"]["total_citations"] == 0
    assert result["citation_validation"]["valid_count"] == 0
    assert result["citation_validation"]["invalid_count"] == 0

    assert result["evidence_verification"]["total_claims"] == 0
    assert result["evidence_verification"]["not_supported_count"] == 0


def test_pipeline_rejects_empty_query():
    """Test that an empty query raises a ValueError."""

    with pytest.raises(ValueError):
        pipeline.answer_question("")


def test_pipeline_calls_evidence_verifier(
    monkeypatch,
    sample_chunks,
    sample_evidence_verification,
):
    """Test that the generated answer reaches the NLI verifier."""

    verification_calls = []

    monkeypatch.setattr(
        pipeline,
        "retrieve",
        lambda *args, **kwargs: sample_chunks,
    )

    generated_answer = (
        "Machine learning learns from data. [Source 1, Page 5]"
    )

    monkeypatch.setattr(
        pipeline,
        "generate_response",
        lambda *args, **kwargs: generated_answer,
    )

    def mock_verify_claims(answer, chunks):
        verification_calls.append({
            "answer": answer,
            "chunks": chunks,
        })
        return sample_evidence_verification

    monkeypatch.setattr(
        pipeline,
        "verify_claims",
        mock_verify_claims,
    )

    result = pipeline.answer_question("What is machine learning?")

    assert len(verification_calls) == 1
    assert verification_calls[0]["answer"] == generated_answer
    assert verification_calls[0]["chunks"] == sample_chunks

    assert result["evidence_verification"] == sample_evidence_verification
