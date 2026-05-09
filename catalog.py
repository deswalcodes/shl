"""SHL Product Catalog loading, indexing, and retrieval."""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

# Maps catalog 'keys' to single-letter test_type codes
KEY_TO_CODE = {
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Simulations": "S",
    "Development & 360": "D",
    "Assessment Exercises": "E",
}


@dataclass
class Assessment:
    """Represents a single SHL assessment product."""
    entity_id: str
    name: str
    link: str
    job_levels: List[str] = field(default_factory=list)
    languages: List[str] = field(default_factory=list)
    duration: str = ""
    remote: str = ""
    adaptive: str = ""
    description: str = ""
    keys: List[str] = field(default_factory=list)
    test_type: str = ""

    @staticmethod
    def from_dict(data: dict) -> "Assessment":
        keys = data.get("keys", [])
        codes = [KEY_TO_CODE[k] for k in keys if k in KEY_TO_CODE]
        return Assessment(
            entity_id=data.get("entity_id", ""),
            name=data.get("name", ""),
            link=data.get("link", ""),
            job_levels=data.get("job_levels", []),
            languages=data.get("languages", []),
            duration=data.get("duration", ""),
            remote=data.get("remote", ""),
            adaptive=data.get("adaptive", ""),
            description=data.get("description", ""),
            keys=keys,
            test_type=",".join(codes) if codes else "K",
        )

    def to_search_text(self) -> str:
        """Rich text representation for TF-IDF indexing."""
        parts = [
            self.name,
            self.name,  # double-weight the name
            self.description,
            f"job levels: {' '.join(self.job_levels)}",
            f"categories: {' '.join(self.keys)}",
            f"languages: {' '.join(self.languages)}",
        ]
        if self.duration:
            parts.append(f"duration: {self.duration}")
        if self.remote == "yes":
            parts.append("remote online")
        if self.adaptive == "yes":
            parts.append("adaptive")
        return " | ".join(filter(None, parts))

    def to_context_string(self) -> str:
        """Detailed string for LLM context."""
        langs = ", ".join(self.languages[:3])
        if len(self.languages) > 3:
            langs += f" (+{len(self.languages)-3} more)"
        return (
            f"- **{self.name}** [test_type={self.test_type}]\n"
            f"  URL: {self.link}\n"
            f"  Description: {self.description}\n"
            f"  Job Levels: {', '.join(self.job_levels)}\n"
            f"  Duration: {self.duration or 'N/A'} | "
            f"Remote: {self.remote} | Adaptive: {self.adaptive}\n"
            f"  Languages: {langs}\n"
            f"  Categories: {', '.join(self.keys)}"
        )


class CatalogIndex:
    """TF-IDF based search index over the SHL assessment catalog."""

    def __init__(self, catalog_path: str = "shl_product_catalog.json"):
        self.assessments: List[Assessment] = []
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=8000,
            sublinear_tf=True,
        )
        self.tfidf_matrix = None
        self._name_index: dict = {}  # lowercase name -> Assessment
        self._load(catalog_path)

    def _load(self, path: str):
        """Load catalog from JSON and build the TF-IDF index."""
        catalog_path = Path(path)
        if not catalog_path.exists():
            raise FileNotFoundError(f"Catalog file not found: {path}")

        with open(catalog_path, "r", encoding="utf-8") as f:
            raw = f.read()
        data = json.loads(raw, strict=False)

        # Only include assessments with status "ok"
        self.assessments = [
            Assessment.from_dict(item)
            for item in data
            if item.get("status", "").lower() == "ok"
        ]
        logger.info(f"Loaded {len(self.assessments)} assessments from catalog")

        # Build name index for fast lookup
        for a in self.assessments:
            self._name_index[a.name.lower()] = a

        # Build TF-IDF index
        texts = [a.to_search_text() for a in self.assessments]
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        logger.info("TF-IDF index built successfully")

    def search(self, query: str, top_k: int = 25) -> List[Tuple[Assessment, float]]:
        """Search for assessments matching the query. Returns (assessment, score) pairs."""
        if not query.strip():
            return []
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.tfidf_matrix)[0]
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            (self.assessments[i], float(scores[i]))
            for i in top_indices
            if scores[i] > 0.01
        ]

    def find_by_name(self, name: str):
        """Find an assessment by exact or partial name match."""
        name_lower = name.lower()
        if name_lower in self._name_index:
            return self._name_index[name_lower]
        # Partial match
        for key, assessment in self._name_index.items():
            if name_lower in key or key in name_lower:
                return assessment
        return None

    def get_all_assessments(self) -> List[Assessment]:
        return self.assessments
