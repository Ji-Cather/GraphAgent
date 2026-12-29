from . import article_memory_registry
from LLMGraph.memory.base import BaseMemory
from typing import List, Sequence,Union,Dict


from agentscope.message import Msg
from .. import select_to_last_period
import random
import copy
import math
from numbers import Integral, Real

@article_memory_registry.register("rational_memory")
class RationalMemory(BaseMemory):

    articles:List[Msg] = []
    cited_articles:Dict[str,List[float]] ={}
    interested_topics: list = []

    def __init__(self,**kwargs):
        super().__init__(**kwargs)
       
    
    @staticmethod
    def validate_citation_reasons(citation_reasons, citation_titles):
        """Validate a complete batch before changing either memory collection.

        The canonical citation_reasons contain motive importance (0..10).
        part_reason describes selection preferences and never adds a second
        importance observation for the same citation.
        """
        if not isinstance(citation_titles, list) or any(
                not isinstance(title, str) or not title for title in citation_titles):
            raise ValueError("citations must be a list of nonempty titles")
        if not isinstance(citation_reasons, list):
            raise ValueError("citation_reasons must be a list")
        pending = {}
        seen_indices = set()
        for reason in citation_reasons:
            if not isinstance(reason, dict):
                raise ValueError("each citation reason must be an object")
            index = reason.get("index")
            if (isinstance(index, bool) or not isinstance(index, Integral)
                    or not 1 <= index <= len(citation_titles)):
                raise ValueError("citation index must be a 1-based integer in range")
            if index in seen_indices:
                raise ValueError("duplicate citation index")
            seen_indices.add(index)
            importance = reason.get("importance")
            if (isinstance(importance, bool) or not isinstance(importance, Real)
                    or not math.isfinite(importance) or not 0 <= importance <= 10):
                raise ValueError("citation importance must be a finite number in [0, 10]")
            title = citation_titles[index - 1]
            if title in pending:
                raise ValueError("a cited title may have only one importance per article")
            pending[title] = float(importance)
        return pending

    @staticmethod
    def _ranked_citations(cited_articles):
        # Mean importance descending; title ascending makes tied results stable
        # across insertion order and after loading saved memory.
        return sorted(cited_articles.items(),
                      key=lambda item: (-sum(item[1]) / len(item[1]), item[0]))

    def add_message(self, research_content: Msg):
        content = research_content.content
        citation_titles = content.get("citations", [])
        # Older saved articles have motive_reason without the canonical key.
        # Read that field only as a fallback; part_reason is never a weight.
        pending = self.validate_citation_reasons(
            content.get("citation_reasons", content.get("motive_reason", [])),
            citation_titles)
        updated = {title: list(weights) for title, weights in self.cited_articles.items()}
        for title, importance in pending.items():
            updated.setdefault(title, []).append(importance)
        # Validation and ranking finish before committing the batch. Invalid
        # responses cannot leave a partially recorded article or citation list.
        updated = dict(self._ranked_citations(updated))
        self.articles.append(copy.deepcopy(content))
        self.cited_articles = updated

    def retrieve_article_memory(self,
                         topk = 10,
                        upper_token = 1e3):
        

        citation_header = """
Here's the articles you have cited in your past research:
"""

        citation_template = """
{idx}. {title}:{importance:.1f}
"""     

        if isinstance(topk, bool) or not isinstance(topk, Integral) or topk < 0:
            raise ValueError("topk must be a nonnegative integer")
        most_used_papers = self._ranked_citations(self.cited_articles)[:topk]

        papers_str = "\n".join([
            citation_template.format(
                idx=idx+1,
                title=title,
                importance=sum(importance)/len(importance)
            ) for idx, (title, importance) in enumerate(most_used_papers)
        ])
        
        memory = citation_header + papers_str
        if len(memory)> upper_token:
            return select_to_last_period(memory, upper_token)
        return memory
    
    def update_interested_topics(self,topics:list):
        if isinstance(topics,str):topics = [topics]
        self.interested_topics.extend(topics)

    def return_interested_topics(self,k = 10):
        return_topics = []
        if k < len(self.interested_topics):
            return_topics = random.sample(self.interested_topics,k)
        else:
            return_topics = self.interested_topics
        return list(set(return_topics))