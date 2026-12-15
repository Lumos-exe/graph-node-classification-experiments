"""
Dataset-specific metadata (relations and node-type descriptors).
"""

from typing import Dict

# Relation between the target node and its 1-hop neighbor nodes
RELATIONS: Dict[str, str] = {
    "amazon-computers": "co-purchase",
    "amazon-photo": "co-purchase",
    "ogbn-products": "co-purchase",
    "ogbn-arxiv": "citation",
    "pubmed": "citation",
    "cora": "citation",
    "citeseer": "citation",
    "wikics": "hyperlink",
    "photo": "co-purchase",
    "history": "co-purchase",
    "instagram": "following",
}

# How to refer to the node texts in natural language inside the prompt
NODE_TYPES: Dict[str, str] = {
    "amazon-computers": "product text",
    "amazon-photo": "product text",
    "ogbn-products": "product description",
    "ogbn-arxiv": "paper title and abstract",
    "pubmed": "paper title and abstract",
    "cora": "paper segment",
    "citeseer": "paper segment",
    "wikics": "wikipedia article",
    "photo": "customer review",
    "history": "product description",
    "instagram": "user bio",
}
