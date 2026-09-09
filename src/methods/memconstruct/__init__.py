"""Index construction methods."""

from .repeatmem import (
    EXTRACTION_SYSTEM,
    VERIFICATION_SYSTEM,
    FINALIZATION_SYSTEM,
    session_chunks,
    make_batches,
    extraction_messages,
    parse_extraction_response,
    deduplicate_cards,
    card_text,
    candidate_pairs,
    verification_messages,
    parse_verification_response,
    UnionFind,
    verified_clusters,
    finalization_messages,
    parse_finalization_response,
    BuildConfig,
    RepeatIndexBuilder,
    build_index_payload,
    validate_legacy_opaque_corpus,
    convert_legacy_index,
)

__all__ = ['EXTRACTION_SYSTEM', 'VERIFICATION_SYSTEM', 'FINALIZATION_SYSTEM', 'session_chunks', 'make_batches', 'extraction_messages', 'parse_extraction_response', 'deduplicate_cards', 'card_text', 'candidate_pairs', 'verification_messages', 'parse_verification_response', 'UnionFind', 'verified_clusters', 'finalization_messages', 'parse_finalization_response', 'BuildConfig', 'RepeatIndexBuilder', 'build_index_payload', 'validate_legacy_opaque_corpus', 'convert_legacy_index']

# The standardized OpenIE constructor is the default public implementation.
from .openie import (
    NER_SYSTEM,
    TRIPLE_SYSTEM,
    OPENIE_PROTOCOL,
    PHRASE_NORMALIZATION,
    ner_messages,
    parse_ner_response,
    triple_messages,
    parse_triple_response,
    normalize_phrase,
    aggregate_phrase_index,
    BuildConfig,
    RepeatIndexBuilder,
    build_index_payload,
)

__all__ = [name for name in globals() if not name.startswith("_")]
