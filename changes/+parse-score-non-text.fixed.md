`parse_score`, the default parse of `llm_judge`, raises its `ValueError` for a reply that is not text, such as `None`, instead of an `AttributeError`.
