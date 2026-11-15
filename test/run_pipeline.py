
from app.pipeline import answer_question


def run_pipeline():
    query = "What is machine learning?"

    print("\n" + "=" * 65)
    print("NOTEWISE - REAL END-TO-END PIPELINE")
    print("=" * 65)

    print("\nQuestion:")
    print(query)

    print("\nRunning retrieval, generation, and verification...")
    print("This may take some time while the models load.")

    result = answer_question(query, top_k=3)

    print("\n" + "-" * 65)
    print("GENERATED ANSWER")
    print("-" * 65)
    print(result["answer"])

    print("\n" + "-" * 65)
    print("RETRIEVED SOURCES")
    print("-" * 65)

    for source in result["sources"]:
        print(
            f"Document: {source['document_id']} | "
            f"Page: {source['page_number']} | "
            f"Chunk: {source['chunk_id']} | "
            f"Score: {source['score']:.4f}"
        )

    print("\n" + "-" * 65)
    print("CITATION VALIDATION")
    print("-" * 65)

    print(result["citation_validation"])

    print("\n" + "-" * 65)
    print("NLI EVIDENCE VERIFICATION")
    print("-" * 65)

    verification = result["evidence_verification"]

    print(f"Total claims: {verification['total_claims']}")
    print(f"Supported: {verification['supported_count']}")
    print(f"Contradicted: {verification['contradicted_count']}")
    print(f"Not supported: {verification['not_supported_count']}")

    for claim in verification["claims"]:
        print("\nClaim:", claim["claim"])
        print("Status:", claim["status"])
        print("Score:", claim["score"])
        print("Evidence:", claim["evidence"])

    print("\n" + "=" * 65)
    print("END-TO-END EXPERIMENT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    run_pipeline()
