from typing import Any, Sequence
from ..common import (
    dedupe,
)

def reciprocal_rank_fusion(
    baseline_ranked_ids: Sequence[str],
    repeatmem_ranked_ids: Sequence[str],
    *,
    kappa: float = 60.0,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Fuse two rankings with equal-weight RRF and deterministic tie-breaking."""

    if kappa < 0:
        raise ValueError("RRF kappa must be nonnegative")
    baseline = dedupe(baseline_ranked_ids)
    repeatmem = dedupe(repeatmem_ranked_ids)
    candidates = dedupe([*baseline, *repeatmem])
    rank_maps = [
        {document_id: rank for rank, document_id in enumerate(ranking, start=1)}
        for ranking in (baseline, repeatmem)
    ]
    first_seen = {
        document_id: position for position, document_id in enumerate(candidates)
    }
    details = []
    for document_id in candidates:
        ranks = [mapping[document_id] for mapping in rank_maps if document_id in mapping]
        score = sum(
            1.0 / (kappa + mapping[document_id])
            for mapping in rank_maps
            if document_id in mapping
        )
        details.append(
            {
                "document_id": document_id,
                "rrf_score": score,
                "native_rank": rank_maps[0].get(document_id),
                "repeatmem_rank": rank_maps[1].get(document_id),
                "ranking_count": len(ranks),
                "best_rank": min(ranks),
                "first_seen": first_seen[document_id],
            }
        )
    details.sort(
        key=lambda item: (
            -float(item["rrf_score"]),
            -int(item["ranking_count"]),
            int(item["best_rank"]),
            int(item["first_seen"]),
            str(item["document_id"]),
        )
    )
    return [str(item["document_id"]) for item in details], details