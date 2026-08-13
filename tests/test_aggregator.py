from aggregator import aggregate
from research_types import ToolResult


def test_aggregate_deduplicates_claims_and_preserves_sources() -> None:
    results = [
        ToolResult(
            sub_query_id="one",
            tool="tavily",
            round=1,
            raw={"title": "Finding", "snippet": "Evidence supports the hypothesis."},
            source_url="https://example.com/one",
        ),
        ToolResult(
            sub_query_id="two",
            tool="arxiv",
            round=2,
            raw={"title": "Finding", "snippet": "Evidence supports the hypothesis."},
            source_url="https://example.com/two",
        ),
    ]

    document = aggregate(results)

    assert len(document.claims) == 1
    assert document.claims[0].sources == ["https://example.com/one", "https://example.com/two"]


def test_aggregate_excludes_failed_results() -> None:
    document = aggregate(
        [
            ToolResult(
                sub_query_id="failed",
                tool="tavily",
                round=1,
                raw={"snippet": "This must not appear."},
                error="network unavailable",
            )
        ]
    )

    assert document.claims == []
