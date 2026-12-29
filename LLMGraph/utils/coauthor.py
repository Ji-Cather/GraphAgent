"""Coauthor relationships derived from distinct authors of the same paper."""

from copy import deepcopy
from itertools import combinations


def unique_author_ids(author_ids):
    """Keep author order while removing repeats; IDs in this dataset are strings."""
    if not isinstance(author_ids, (list, tuple)) or any(
        not isinstance(author_id, str) for author_id in author_ids
    ):
        raise ValueError("author_ids must be a list of string IDs")
    return list(dict.fromkeys(author_ids))


def iter_coauthor_pairs(author_ids):
    return combinations(unique_author_ids(author_ids), 2)


def update_coauthor_ids(author_data, author_ids):
    """Add a paper's collaborators symmetrically, without repeats or self links.

    Old self links and repeats in participating records are removed. Historical
    missing or incorrect collaborations must be rebuilt from article metadata.
    """
    authors = unique_author_ids(author_ids)
    unknown = set(authors).difference(author_data)
    if unknown:
        raise ValueError(f"unknown author IDs: {sorted(unknown)}")
    for author_id in authors:
        coauthors = author_data[author_id].get("co_author_ids", [])
        author_data[author_id]["co_author_ids"] = list(dict.fromkeys(
            coauthor for coauthor in [*coauthors, *authors]
            if coauthor != author_id
        ))


def rebuild_coauthor_ids(article_meta_data, author_data):
    """Return a copy rebuilt exclusively from the supplied complete paper set."""
    rebuilt = deepcopy(author_data)
    for author in rebuilt.values():
        author["co_author_ids"] = []
    for article in article_meta_data.values():
        update_coauthor_ids(rebuilt, article["author_ids"])
    return rebuilt
