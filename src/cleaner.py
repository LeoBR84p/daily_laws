"""
Text cleaning pipeline for markdown_raw → markdown_rich.

markdown_raw  : HTML converted to Markdown (html2text), content only.
markdown_rich : Normalized, stopword-free, lemmatized bag of unique terms
                ready for NLP / information retrieval.

Pipeline (markdown_rich):
  1  Strip Markdown syntax → plain text
  2  Lowercase
  3  Remove CPF / CNPJ / process numbers
  4  Remove dates (numeric and written-out)
  5  Remove cargo siglas  (Art., §, Inc., Alínea …)
  6  Remove ordinal numbers (1º, primeiro …)
  7  Remove Roman numerals
  8  Tokenize and lemmatize with spaCy  (proper PT text still intact)
  9  Normalize NFD → strip combining diacritics  (ã→a, ç→c, é→e …)
  10 Remove punctuation from tokens
  11 Remove stopwords (NLTK PT) + common_words from config
  12 Deduplicate tokens (preserve first-occurrence order)
"""

from __future__ import annotations

import html
import logging
import re
import unicodedata
from typing import Any, Optional

import html2text
import nltk  # type: ignore[import-untyped]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pre-compiled regex patterns
# ---------------------------------------------------------------------------

# CPF: 000.000.000-00 or 11 digits
_CPF = re.compile(r"\b\d{3}[.\-]?\d{3}[.\-]?\d{3}[.\-]?\d{2}\b")

# CNPJ: 00.000.000/0000-00 or 14 digits
_CNPJ = re.compile(r"\b\d{2}[.\-]?\d{3}[.\-]?\d{3}[/\-]?\d{4}[.\-]?\d{2}\b")

# CNJ process number: 0000000-00.0000.0.00.0000
_PROCESS = re.compile(r"\b\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4}\b")

# Written-out dates ("26 de maio de 2026")
_DATE_WRITTEN = re.compile(
    r"\b\d{1,2}\s+de\s+(?:janeiro|fevereiro|mar[cç]o|abril|maio|junho|julho|agosto"
    r"|setembro|outubro|novembro|dezembro)\s+de\s+\d{4}\b",
    re.IGNORECASE,
)

# Numeric dates (DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY)
_DATE_NUM = re.compile(r"\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}\b")

# Cargo / legal siglas (including artigo, caput)
_CARGO = re.compile(
    r"\b(?:art|arts|artigo|artigos|caput|par[aá]grafo|par[aá]grafos|inc|inciso|incisos"
    r"|al[ií]nea|al[ií]neas|cap[ií]tulo|t[ií]tulo|subse[cç][aã]o"
    r"|subpar[aá]grafo|se[cç][aã]o|§)\b\.?\s*",
    re.IGNORECASE,
)

# Ordinal numbers: 1º, 2ª, 3o, 4a …
_ORDINAL_NUM = re.compile(r"\b\d+[oaº°ª]\b")

# Written ordinal words
_ORDINAL_WORD = re.compile(
    r"\b(?:primeiro|primeira|segundo|segunda|terceiro|terceira|quarto|quarta"
    r"|quinto|quinta|sexto|sexta|s[eé]timo|s[eé]tima|oitavo|oitava|nono|nona"
    r"|d[eé]cimo|d[eé]cima|vig[eé]simo|vig[eé]sima|trig[eé]simo|trig[eé]sima"
    r"|quadrag[eé]simo|quinquag[eé]simo|sexag[eé]simo|septuag[eé]simo"
    r"|octog[eé]simo|nonag[eé]simo|cent[eé]simo|mil[eé]simo)\b",
    re.IGNORECASE,
)

# Roman numerals (standalone word)
_ROMAN = re.compile(
    r"\b(M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3}))\b",
    re.IGNORECASE,
)

# Standalone month names (months not part of a full written-out date)
_MONTHS = re.compile(
    r"\b(?:janeiro|fevereiro|mar[cç]o|abril|maio|junho|julho|agosto"
    r"|setembro|outubro|novembro|dezembro)\b",
    re.IGNORECASE,
)

# Standalone numbers (bare integers not already caught by date/CPF/CNPJ patterns)
_STANDALONE_NUM = re.compile(r"\b\d+\b")

# "nº" and all common variants (nº, n°, n.º, n. º, Nº — no word-boundary assumptions)
_NUMERO = re.compile(r"n\s*\.?\s*[º°]", re.IGNORECASE)

# Markdown artifacts
_MD_IMG = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]+\)")
_MD_HEADER = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_MD_BOLD = re.compile(r"\*\*([^*]+)\*\*|\*([^*]+)\*|__([^_]+)__|_([^_]+)_")
_MD_CODE_BLOCK = re.compile(r"```[\s\S]*?```")
_MD_INLINE_CODE = re.compile(r"`[^`]+`")
_MD_TABLE_CELL = re.compile(r"\|[^|\n]*")
_MD_LIST_MARKER = re.compile(r"^[\-\*\+>]\s+", re.MULTILINE)

_PUNCTUATION = re.compile(r'[!"#$%&\'()*+,\-./:;<=>?@\[\\\]^_`{|}~]')
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")


def _ensure_nltk_resources() -> None:
    for resource, kind in [("stopwords", "corpora"), ("punkt", "tokenizers")]:
        try:
            nltk.data.find(f"{kind}/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


class MarkdownCleaner:
    """Converts raw HTML → markdown_raw and markdown_raw → markdown_rich."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.nlp_cfg = config.get("nlp", {})
        self.common_words: set[str] = set(config.get("common_words", []))

        # html2text converter for markdown_raw
        self._h2t = html2text.HTML2Text()
        self._h2t.ignore_links = False
        self._h2t.ignore_images = True
        self._h2t.body_width = 0
        self._h2t.unicode_snob = True
        self._h2t.ignore_tables = False

        _ensure_nltk_resources()

        self._nlp = None          # lazy-loaded spaCy model
        self._nlp_unavailable = False
        self._stopwords_cache: Optional[set[str]] = None
        self._norm_stopwords_cache: Optional[set[str]] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def html_to_markdown(self, html_content: str) -> str:
        """Convert an HTML fragment to Markdown (markdown_raw)."""
        try:
            md = self._h2t.handle(html_content)
            md = _MULTI_NEWLINE.sub("\n\n", md)
            return md.strip()
        except Exception as exc:
            logger.warning("html2text failed (%s); stripping tags as fallback", exc)
            clean = re.sub(r"<[^>]+>", " ", html_content)
            return re.sub(r"\s+", " ", html.unescape(clean)).strip()

    def to_markdown_rich(self, markdown_raw: str) -> str:
        """
        Full NLP cleaning pipeline.  Returns a space-joined string of unique,
        lemmatised, normalised tokens with no stopwords, ordinals, CPF/CNPJ,
        dates, Roman numerals, or punctuation.
        """
        text = markdown_raw

        # 1. Strip Markdown syntax → plain text
        text = _MD_CODE_BLOCK.sub(" ", text)
        text = _MD_INLINE_CODE.sub(" ", text)
        text = _MD_IMG.sub(" ", text)
        text = _MD_LINK.sub(r"\1", text)
        text = _MD_HEADER.sub(" ", text)
        text = _MD_BOLD.sub(lambda m: next((g for g in m.groups() if g), ""), text)
        text = _MD_LIST_MARKER.sub(" ", text)
        text = _MD_TABLE_CELL.sub(" ", text)

        # 2. Lowercase
        text = text.lower()

        # 3. Remove structured patterns
        text = _CPF.sub(" ", text)
        text = _CNPJ.sub(" ", text)
        text = _PROCESS.sub(" ", text)
        text = _DATE_WRITTEN.sub(" ", text)
        text = _DATE_NUM.sub(" ", text)
        text = _CARGO.sub(" ", text)
        text = _ORDINAL_NUM.sub(" ", text)
        text = _ORDINAL_WORD.sub(" ", text)
        text = _ROMAN.sub(" ", text)
        text = _MONTHS.sub(" ", text)
        text = _NUMERO.sub(" ", text)
        text = _STANDALONE_NUM.sub(" ", text)

        # Collapse whitespace before NLP
        text = _MULTI_SPACE.sub(" ", text).strip()

        # 4. Lemmatize (spaCy works best on accented PT text)
        nlp = self._get_nlp()
        if nlp is not None:
            doc = nlp(text)
            tokens: list[str] = []
            for tok in doc:
                if tok.is_space or tok.is_punct or not tok.lemma_.strip():
                    continue
                # spaCy PT returns space-joined lemmas for contractions
                # e.g. "do" → "de o", "no" → "em o" — split them
                for sub in tok.lemma_.split():
                    if sub.strip():
                        tokens.append(sub)
        else:
            tokens = re.findall(r"\b\w+\b", text)

        # 5. NFD normalization: strip combining diacritics (ã→a, ç→c, é→e …)
        norm_tokens: list[str] = []
        for tok in tokens:
            nfkd = unicodedata.normalize("NFD", tok)
            norm = "".join(c for c in nfkd if unicodedata.category(c) != "Mn")
            # Remove any residual punctuation inside a token
            norm = _PUNCTUATION.sub("", norm)
            if norm:
                norm_tokens.append(norm)

        # 6. Remove stopwords + common_words (accent-normalised comparison)
        sw = self._norm_stopwords
        clean_tokens = [t for t in norm_tokens if t not in sw and len(t) > 1]

        # 7. Deduplicate (preserve first-occurrence order)
        seen: set[str] = set()
        deduped: list[str] = []
        for tok in clean_tokens:
            if tok not in seen:
                seen.add(tok)
                deduped.append(tok)

        return " ".join(deduped)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_nlp(self):
        if self._nlp_unavailable:
            return None
        if self._nlp is not None:
            return self._nlp
        if not self.nlp_cfg.get("lemmatize", True):
            self._nlp_unavailable = True
            return None
        try:
            import spacy  # noqa: PLC0415

            model = self.nlp_cfg.get("spacy_model", "pt_core_news_sm")
            self._nlp = spacy.load(model, disable=["parser", "ner"])
            logger.info("Loaded spaCy model: %s", model)
        except Exception as exc:
            logger.warning(
                "spaCy model unavailable (%s). Lemmatization disabled. "
                "Install with: python -m spacy download %s",
                exc,
                self.nlp_cfg.get("spacy_model", "pt_core_news_sm"),
            )
            self._nlp_unavailable = True
        return self._nlp

    @property
    def _stopwords(self) -> set[str]:
        if self._stopwords_cache is None:
            try:
                from nltk.corpus import stopwords  # type: ignore[import-untyped]  # noqa: PLC0415

                pt_sw = set(stopwords.words("portuguese"))
            except Exception:
                pt_sw = set()
            self._stopwords_cache = pt_sw | self.common_words
        return self._stopwords_cache

    @property
    def _norm_stopwords(self) -> set[str]:
        """Accent-normalised stopwords for comparison after NFD step."""
        if self._norm_stopwords_cache is None:
            result: set[str] = set()
            for word in self._stopwords:
                nfkd = unicodedata.normalize("NFD", word)
                norm = "".join(c for c in nfkd if unicodedata.category(c) != "Mn")
                result.add(norm)
            self._norm_stopwords_cache = result
        return self._norm_stopwords_cache
