from LLMGraph.retriever import retriever_registry
from langchain_core.vectorstores import VectorStoreRetriever
from typing import (
    Dict,
    Callable)
from langchain_core.pydantic_v1 import root_validator
from functools import cmp_to_key
from datetime import datetime, timezone
from decimal import Decimal
import json
import math


# similarity_search_with_relevance_scores returns normalized relevance (higher
# is better), unlike FAISS similarity_search_with_score's raw L2 distances.
# Fixed bins keep citation/recency preference transitive: pairwise distance
# thresholds can create sorting cycles. Bin boundaries are multiples of 0.05.
RELEVANCE_BIN_WIDTH = Decimal("0.05")


def _relevance(item):
    score = float(item[1])
    if not math.isfinite(score):
        raise ValueError("retrieval relevance scores must be finite")
    return score


def _stable_document_key(doc):
    metadata = doc.metadata
    identity = next((str(metadata[key]) for key in
                     ("MovieId", "id", "title", "Title", "source")
                     if metadata.get(key) is not None), "")
    # Full content resolves collisions in titles/IDs without object addresses or
    # input-position tie breaks. Identical documents are equivalent.
    return (identity, json.dumps(metadata, sort_keys=True, default=str),
            doc.page_content)


def _numeric_priority(value):
    try:
        if isinstance(value, datetime):
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            value = value.timestamp()
        value = float(value)
        return value if math.isfinite(value) else float("-inf")
    except (TypeError, ValueError, OverflowError):
        return float("-inf")


def _ranking_key(item, priority_field=None):
    score = _relevance(item)
    bucket = math.floor(Decimal(str(score)) / RELEVANCE_BIN_WIDTH)
    priority = _numeric_priority(item[0].metadata.get(priority_field))
    return (-bucket, -priority, -score, _stable_document_key(item[0]))


def _compare_keys(key1, key2):
    return (key1 > key2) - (key1 < key2)


def compare_article_items(item1, item2):
    return _compare_keys(_ranking_key(item1, "cited"),
                         _ranking_key(item2, "cited"))


def compare_movie_items(item1, item2):
    return _compare_keys(_ranking_key(item1, "Timestamp"),
                         _ranking_key(item2, "Timestamp"))


def compare_social_items(item1, item2):
    try:
        return item2[1] - item1[1]
    except:
        raise NotImplementedError("Only support score_cite==True for social environment!")


@retriever_registry.register("graph_vector_retriever")
class GraphVectorRetriever(VectorStoreRetriever):
    
    compare_function: Callable = None
    cache: dict = {}
    
    
    def __init__(self,
                 compare_function_type: str, # article / movie
                 **kwargs):
        compare_function_map ={
            "article": compare_article_items,
            "movie": compare_movie_items,
            "social": compare_social_items
        }
        compare_function = compare_function_map.get(compare_function_type)

        
        super().__init__(compare_function = compare_function,
                         **kwargs)
    

        
        
    @root_validator()
    def validate_search_type(cls, values: Dict) -> Dict:
        """Validate search type."""
        search_type = values["search_type"]
        if search_type not in cls.allowed_search_types:
            raise ValueError(
                f"search_type of {search_type} not allowed. Valid values are: "
                f"{cls.allowed_search_types}"
            )
        if search_type == "similarity_score_threshold":
            score_threshold = values["search_kwargs"].get("score_threshold")
            if (score_threshold is None) or (not isinstance(score_threshold, float)):
                raise ValueError(
                    "`score_threshold` is not specified with a float value(0~1) "
                    "in `search_kwargs`."
                )
        
        if values["search_kwargs"].get("score_cite") is not None:
            score_cite =  values["search_kwargs"].get("score_cite")
            if score_cite and search_type == "mmr":
                raise NotImplementedError("'score_cite == True' is not supported for mmr searching")
        
        return values
    
    def _get_relevant_documents(
        self, query: str, *, run_manager
    ) :
        
        if "similarity" in self.search_type:
            docs_and_similarities = (
                self.vectorstore.similarity_search_with_relevance_scores(
                    query, **self.search_kwargs
                )
            )
            score_cite = self.search_kwargs.get("score_cite",False)
            if score_cite:
                docs_and_similarities = sorted(docs_and_similarities, 
                key=cmp_to_key(self.compare_function))
            docs = [doc for doc,_ in docs_and_similarities]
            
        elif self.search_type == "mmr":
            docs = self.vectorstore.max_marginal_relevance_search(
                query, **self.search_kwargs
            )
        else:
            raise ValueError(f"search_type of {self.search_type} not allowed.")
        return docs


    @classmethod
    def from_db(cls, 
                vectorstore,
                 **kwargs):
        tags = kwargs.pop("tags", None) or []
        tags.extend(vectorstore._get_retriever_tags())
        return cls(vectorstore = vectorstore,
                   **kwargs,
                   tags = tags
                   )
        
