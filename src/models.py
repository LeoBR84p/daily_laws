"""Data model for a single DOU article record."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ArticleRecord:
    uuid: str            # UUID5 deterministic from article URL
    date: str            # ISO format YYYY-MM-DD
    section: str         # e.g. "Seção 1"
    entity: str          # First-level organ  (first item after section in Órgão field)
    sub_entity: Optional[str]  # Remaining items joined by " / " when more than one
    title: str           # Article title
    url: str             # Canonical URL of the article
    markdown_raw: str    # Full article content converted to Markdown
    markdown_rich: str   # Cleaned / normalised bag-of-words for NLP

    def to_dict(self) -> dict[str, str | None]:
        return {
            "uuid": self.uuid,
            "date": self.date,
            "section": self.section,
            "entity": self.entity,
            "sub_entity": self.sub_entity,
            "title": self.title,
            "url": self.url,
            "markdown_raw": self.markdown_raw,
            "markdown_rich": self.markdown_rich,
        }
