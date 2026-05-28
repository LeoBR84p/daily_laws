"""
Playwright-based scraper for DOU (Diário Oficial da União) Section 1.

Flow
----
1. Open the leiturajornal listing page for the requested date.
2. Collect all article (title, url) pairs across paginated pages.
3. For each article URL:
   a. Navigate with Playwright (JS-rendered).
   b. Extract the content container via multiple CSS / text heuristics.
   c. Parse the "Órgão:" metadata for entity / sub_entity.
   d. Convert HTML → markdown_raw via html2text.
   e. Run the NLP pipeline → markdown_rich.
4. Return a list of ArticleRecord instances.

Article URL format: https://www.in.gov.br/web/dou/-/<slug>
Pagination param  : &pagina=N  (N ≥ 2; page 1 has no param)
"""

from __future__ import annotations

import asyncio
import html as _html
import logging
import re
import uuid
from copy import deepcopy
from typing import Any, Optional

from bs4 import BeautifulSoup, Tag
from playwright.async_api import BrowserContext, Page, async_playwright

from .cleaner import MarkdownCleaner
from .models import ArticleRecord

logger = logging.getLogger(__name__)

_BASE = "https://www.in.gov.br"

# Matches the Órgão: line on the article page
# e.g.  "Órgão: Presidência da República/Casa Civil/Secretaria Especial..."
_ORGAO_RE = re.compile(r"[ÓO]rg[ãa]o\s*:\s*([^\n<\|]+)", re.IGNORECASE)

# "Seção 1\n  Entity\n  ...\n  Edição Nº..." groupings on the listing page
_SECAO_RE = re.compile(r"Se[cç][aã]o\s+\d+", re.IGNORECASE)
_EDICAO_RE = re.compile(r"Edi[cç][aã]o\s+N", re.IGNORECASE)

# Navigation / breadcrumb labels that should never be used as article titles
_NAV_LABELS = re.compile(
    r"caminho\s+d[ae]\s+navega[cç][aã]o|breadcrumb|ir\s+para",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Helper: extract entity / sub_entity from Órgão string
# ---------------------------------------------------------------------------

def _parse_orgao(orgao_str: str) -> tuple[str, Optional[str]]:
    """
    Parse "Entity/Sub/Sub2" → (entity, "Sub / Sub2") or (entity, None).
    """
    parts = [p.strip() for p in orgao_str.split("/") if p.strip()]
    if not parts:
        return "Desconhecido", None
    entity = parts[0]
    sub_entity = " / ".join(parts[1:]) if len(parts) > 1 else None
    return entity, sub_entity


# ---------------------------------------------------------------------------
# Helper: extract entity / sub_entity from listing-page breadcrumb text
# ---------------------------------------------------------------------------

def _parse_breadcrumb_block(text: str) -> tuple[str, Optional[str]]:
    """
    Extract entity hierarchy from the text block after a 'Seção X' line.

    Expected shape (from the DOU listing page):
        Seção 1
          Presidência da República
          Casa Civil
          Secretaria Especial...
          Edição Nº 98 de 27/05/2026 - Pág. 2
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    try:
        sec_idx = next(i for i, ln in enumerate(lines) if _SECAO_RE.match(ln))
    except StopIteration:
        return "Desconhecido", None

    after: list[str] = []
    for ln in lines[sec_idx + 1:]:
        if _EDICAO_RE.match(ln) or ln.lower().startswith("pág"):
            break
        after.append(ln)

    if not after:
        return "Desconhecido", None

    entity = after[0]
    sub_entity = " / ".join(after[1:]) if len(after) > 1 else None
    return entity, sub_entity


# ---------------------------------------------------------------------------
# Main scraper class
# ---------------------------------------------------------------------------

class DouScraper:
    """Playwright-based scraper for DOU Seção 1 Atos Normativos."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.site = config.get("site", {})
        self.browser_cfg = config.get("browser", {})
        self.cleaner = MarkdownCleaner(config)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def scrape(self, date_str: str) -> list[ArticleRecord]:
        """
        Scrape all Section-1 articles for *date_str* (DD-MM-AAAA).

        Returns a list of ArticleRecord instances.
        """
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                headless=self.browser_cfg.get("headless", True),
                slow_mo=self.browser_cfg.get("slow_mo_ms", 0),
            )
            context = await browser.new_context(
                user_agent=self.browser_cfg.get("user_agent", "Mozilla/5.0"),
                locale="pt-BR",
            )
            try:
                records = await self._run(context, date_str)
            finally:
                await browser.close()
        return records

    # ------------------------------------------------------------------
    # Internal orchestration
    # ------------------------------------------------------------------

    async def _run(self, context: BrowserContext, date_str: str) -> list[ArticleRecord]:
        listing_page = await context.new_page()
        listing_page.set_default_timeout(self.browser_cfg.get("timeout_ms", 30000))

        # ---- Step 1: collect all (title, url, entity_hint, sub_entity_hint) ----
        article_items = await self._collect_article_list(listing_page, date_str)
        logger.info("Total articles found on listing pages: %d", len(article_items))

        # ---- Step 2: scrape article pages in parallel ----
        workers = self.browser_cfg.get("workers", 1)
        delay_s = self.browser_cfg.get("delay_between_requests_ms", 500) / 1000.0
        section = self.site.get("default_section", "dou1")
        section_label = "Seção 1" if "dou1" in section.lower() else section.upper()
        date_iso = _date_to_iso(date_str)
        timeout_ms = self.browser_cfg.get("timeout_ms", 30000)
        total = len(article_items)

        logger.info("Scraping %d articles with %d parallel workers", total, workers)
        semaphore = asyncio.Semaphore(workers)
        counter = {"done": 0}

        async def _fetch(idx: int, title: str, url: str,
                         entity_hint: str, sub_hint: Optional[str]
                         ) -> Optional[ArticleRecord]:
            async with semaphore:
                counter["done"] += 1
                logger.info("[%d/%d] %s", counter["done"], total, title[:70])
                art_page = await context.new_page()
                art_page.set_default_timeout(timeout_ms)
                try:
                    return await self._scrape_article(
                        art_page, title, url, entity_hint, sub_hint,
                        date_iso, section_label,
                    )
                except Exception as exc:
                    logger.warning("Skipped %s — %s", url, exc)
                    return None
                finally:
                    await art_page.close()
                    if delay_s > 0:
                        await asyncio.sleep(delay_s)

        tasks = [
            _fetch(i, t, u, e, s)
            for i, (t, u, e, s) in enumerate(article_items, start=1)
        ]
        results = await asyncio.gather(*tasks)
        records = [r for r in results if r is not None]
        return records

    # ------------------------------------------------------------------
    # Listing page: collect article URLs
    # ------------------------------------------------------------------

    async def _collect_article_list(
        self, page: Page, date_str: str
    ) -> list[tuple[str, str, str, Optional[str]]]:
        """
        Returns list of (title, full_url, entity_hint, sub_entity_hint).

        Primary strategy: click "VISUALIZAR EM SUMÁRIO" which renders ALL
        articles on a single page with no pagination.
        Fallback: iterate &pagina=N (legacy, pagination-based).
        """
        base_url = self.site.get("base_url", "https://www.in.gov.br/leiturajornal")
        section = self.site.get("default_section", "dou1")

        url = f"{base_url}?secao={section}&data={date_str}"
        logger.info("Loading listing page → %s", url)
        await self._goto_with_retry(page, url)

        # ── Primary: single-page sumário view ───────────────────────────
        switched = await self._switch_to_sumario(page)
        if switched:
            logger.info("Sumário view active — parsing all articles from single page")
            html_content = await page.content()
            items = _parse_all_article_links(html_content)
            if items:
                logger.info("  → %d articles found in sumário view", len(items))
                return items
            logger.warning("Sumário returned 0 articles; falling back to pagination")

        # ── Fallback: paginated listing ──────────────────────────────────
        logger.info("Using paginated listing approach (fallback)")
        return await self._collect_paginated(page, date_str)

    async def _switch_to_sumario(self, page: Page) -> bool:
        """
        Click the 'VISUALIZAR EM SUMÁRIO' (or 'VISUALIZAR EM LISTA') button.
        The sumário view renders ALL articles on a single page — no pagination.
        Returns True on success, False if the button is not found or click fails.
        """
        try:
            for label in ("VISUALIZAR EM SUMÁRIO", "VISUALIZAR EM LISTA",
                          "Sumário", "Lista"):
                btn = page.get_by_text(label, exact=False).first
                if await btn.count() > 0:
                    await btn.click()
                    try:
                        await page.wait_for_load_state("networkidle", timeout=25_000)
                    except Exception:
                        # Tolerate timeout — the content may already be there
                        await asyncio.sleep(2)
                    logger.info("Clicked '%s'; URL now: %s", label, page.url)
                    return True
            logger.debug("No sumário/lista toggle button found on page")
            return False
        except Exception as exc:
            logger.warning("_switch_to_sumario failed: %s", exc)
            return False

    async def _collect_paginated(
        self, page: Page, date_str: str
    ) -> list[tuple[str, str, str, Optional[str]]]:
        """Paginated fallback: iterate &pagina=N until no new articles appear."""
        base_url = self.site.get("base_url", "https://www.in.gov.br/leiturajornal")
        section = self.site.get("default_section", "dou1")
        max_pages = self.site.get("max_pages")

        results: list[tuple[str, str, str, Optional[str]]] = []
        seen_urls: set[str] = set()
        page_num = 1

        while True:
            url = f"{base_url}?secao={section}&data={date_str}"
            if page_num > 1:
                url += f"&pagina={page_num}"

            logger.info("Paginated listing page %d → %s", page_num, url)
            await self._goto_with_retry(page, url)

            html_content = await page.content()
            items = _parse_listing_html(html_content)

            if not items:
                logger.info("No articles on page %d, stopping.", page_num)
                break

            new_items = [(t, u, e, s) for t, u, e, s in items if u not in seen_urls]
            # DOU redirects out-of-range requests to the last real page:
            # items is non-empty but all URLs are already seen → stop.
            if not new_items:
                logger.info("Page %d: all articles already seen — end of pagination.", page_num)
                break

            for _, u, _, _ in new_items:
                seen_urls.add(u)
            results.extend(new_items)
            logger.info("  → %d new (cumulative: %d)", len(new_items), len(results))

            has_next = await self._has_next_page(page, page_num)
            if not has_next:
                break
            if max_pages and page_num >= max_pages:
                logger.info("Reached max_pages=%d, stopping.", max_pages)
                break
            page_num += 1

        return results

    async def _has_next_page(self, page: Page, current: int) -> bool:
        """Return True only if there is a real next-page link in the paginator."""
        try:
            count_a = await page.locator(
                f"a[href*='pagina={current + 1}']"
            ).count()
            if count_a > 0:
                return True
            all_page_links = await page.locator(
                "a[href*='pagina=']"
            ).all_inner_texts()
            for text in all_page_links:
                try:
                    if int(text.strip()) > current:
                        return True
                except ValueError:
                    pass
            return False
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Individual article page
    # ------------------------------------------------------------------

    async def _scrape_article(
        self,
        page: Page,
        title: str,
        url: str,
        entity_hint: str,
        sub_hint: Optional[str],
        date_iso: str,
        section_label: str,
    ) -> ArticleRecord:
        await self._goto_with_retry(page, url)
        html_content = await page.content()
        soup = BeautifulSoup(html_content, "lxml")

        # ---- Entity from Órgão field (more reliable than listing hint) ----
        entity, sub_entity = self._extract_orgao(soup, entity_hint, sub_hint)

        # ---- Article title: listing title is authoritative; page extraction is fallback ----
        # Guard: if listing gave a navigation label, extract from the page instead
        if title and not _NAV_LABELS.search(title):
            page_title = title
        else:
            page_title = self._extract_title(soup) or "Sem título"

        # ---- Main content HTML ----
        content_html = self._extract_content_html(soup)

        # ---- Markdown conversion ----
        markdown_raw = self.cleaner.html_to_markdown(content_html)
        markdown_rich = self.cleaner.to_markdown_rich(markdown_raw)

        return ArticleRecord(
            uuid=str(uuid.uuid5(uuid.NAMESPACE_URL, url)),
            date=date_iso,
            section=section_label,
            entity=entity,
            sub_entity=sub_entity,
            title=page_title,
            url=url,
            markdown_raw=markdown_raw,
            markdown_rich=markdown_rich,
        )

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    def _extract_orgao(
        self, soup: BeautifulSoup, fallback_entity: str, fallback_sub: Optional[str]
    ) -> tuple[str, Optional[str]]:
        """
        Extract entity / sub_entity from the 'Órgão:' line on the article page.
        Falls back to the hints extracted from the listing page breadcrumb.
        """
        page_text = soup.get_text("\n", strip=True)
        m = _ORGAO_RE.search(page_text)
        if m:
            raw = _html.unescape(m.group(1)).strip()
            entity, sub_entity = _parse_orgao(raw)
            if entity and entity != "Desconhecido":
                return entity, sub_entity
        return fallback_entity, fallback_sub

    def _extract_title(self, soup: BeautifulSoup) -> Optional[str]:
        """Try to extract the article title from the article page heading."""
        # The DOU article page has the title in an h2 BEFORE the "DIÁRIO OFICIAL" h2
        h2s = soup.find_all(["h1", "h2", "h3"])
        for h in h2s:
            text = h.get_text(strip=True)
            skip_patterns = ("DIÁRIO OFICIAL", "DIARIO OFICIAL", "LEITURA", "MENU",
                             "PESQUISA", "IMPRENSA NACIONAL", "Compartilhe")
            if text and not any(p.upper() in text.upper() for p in skip_patterns):
                return text
        return None

    def _extract_content_html(self, soup: BeautifulSoup) -> str:
        """
        Locate the main article content element.

        Priority order:
          1. Well-known DOU CSS class names.
          2. Smallest div containing both "Publicado em:" and "Órgão:".
          3. The div that directly follows the h2 "DIÁRIO OFICIAL DA UNIÃO".
          4. Body fallback.
        """
        # Strategy 1 — known class patterns
        for pattern in [
            re.compile(r"texto[-_]?dou", re.I),
            re.compile(r"texto[-_]?materia", re.I),
            re.compile(r"corpo[-_]?dou", re.I),
            re.compile(r"conteudo[-_]?dou", re.I),
            re.compile(r"dou[-_]?text", re.I),
        ]:
            el = soup.find(class_=pattern)
            if el and len(el.get_text(strip=True)) > 150:
                return self._clean_boilerplate(deepcopy(el))

        # Strategy 2 — smallest element with both markers
        best_el: Optional[Tag] = None
        best_len = float("inf")
        for el in soup.find_all(["div", "section", "article"]):
            txt = el.get_text()
            if (
                "Publicado em:" in txt
                and ("Órgão:" in txt or "Orgao:" in txt.replace("ã", "a"))
                and 200 < len(txt) < best_len
            ):
                best_el = el
                best_len = len(txt)
        if best_el is not None:
            return self._clean_boilerplate(deepcopy(best_el))

        # Strategy 3 — container of h2 "DIÁRIO OFICIAL DA UNIÃO"
        for h2 in soup.find_all(["h2", "h3"]):
            if "DIÁRI" in h2.get_text().upper() and "OFICIAL" in h2.get_text().upper():
                parent = (
                    h2.find_parent("section")
                    or h2.find_parent("article")
                    or h2.find_parent("div")
                )
                if parent and len(parent.get_text(strip=True)) > 150:
                    return self._clean_boilerplate(deepcopy(parent))

        # Fallback — body
        body = soup.find("body")
        return str(body) if body else "<p>Content not found.</p>"

    @staticmethod
    def _clean_boilerplate(el: Tag) -> str:
        """Remove sharing buttons, navigation and footer disclaimers."""
        # Social sharing anchors
        for a in el.find_all(
            "a",
            href=re.compile(r"(facebook|twitter|linkedin|whatsapp|javascript:)", re.I),
        ):
            parent = a.find_parent(["div", "p", "li", "span"])
            if parent:
                parent.decompose()

        # "Este conteúdo não substitui…" disclaimer
        for tag in el.find_all(string=re.compile(r"não substitui o publicado", re.I)):
            p = tag.find_parent(["p", "div", "span"])
            if p:
                p.decompose()

        # "REPORTAR ERRO" and similar footer widgets
        for tag in el.find_all(string=re.compile(r"REPORTAR ERRO|AUDIÊNCIA DO PORTAL", re.I)):
            p = tag.find_parent(["p", "div", "a", "span"])
            if p:
                p.decompose()

        return str(el)

    # ------------------------------------------------------------------
    # Network helpers
    # ------------------------------------------------------------------

    async def _goto_with_retry(self, page: Page, url: str) -> None:
        max_retries: int = self.browser_cfg.get("max_retries", 3)
        timeout: int = self.browser_cfg.get("timeout_ms", 30000)
        for attempt in range(max_retries):
            try:
                await page.goto(url, wait_until="networkidle", timeout=timeout)
                return
            except Exception as exc:
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                logger.warning(
                    "Retry %d/%d for %s — %s — waiting %ds",
                    attempt + 1, max_retries, url, exc, wait,
                )
                await asyncio.sleep(wait)


# ---------------------------------------------------------------------------
# Module-level HTML parsing (used synchronously on page.content())
# ---------------------------------------------------------------------------

def _parse_all_article_links(
    html_content: str,
) -> list[tuple[str, str, str, Optional[str]]]:
    """
    Broad scan for ALL DOU article links in a page — used for the sumário
    (single-page) view where all articles are present without pagination.

    Searches every <a href="/web/dou/-/…"> regardless of parent element.
    """
    soup = BeautifulSoup(html_content, "lxml")
    # url → (title, entity, sub_entity) — heading-sourced titles take priority
    seen: dict[str, tuple[str, str, Optional[str]]] = {}
    link_re = re.compile(r"/web/dou/-/|/materia/")

    # Pass 1: collect titles from heading elements (most reliable)
    for heading in soup.find_all(["h5", "h4", "h3"]):
        a_tag = heading.find("a", href=link_re)
        if not a_tag:
            continue
        href = str(a_tag.get("href", ""))
        title = a_tag.get_text(strip=True)
        if not title or not href:
            continue
        if _NAV_LABELS.search(title):
            continue
        full_url = href if href.startswith("http") else _BASE + href
        if full_url not in seen:
            entity, sub_entity = _entity_from_context(heading)
            seen[full_url] = (title, entity, sub_entity)

    # Pass 2: pick up any remaining links not found in headings,
    # skipping navigation/breadcrumb labels.
    for a_tag in soup.find_all("a", href=link_re):
        href = str(a_tag.get("href", ""))
        title = a_tag.get_text(strip=True)
        if not title or not href:
            continue
        if _NAV_LABELS.search(title):
            continue
        full_url = href if href.startswith("http") else _BASE + href
        if full_url not in seen:
            entity, sub_entity = _entity_from_context(a_tag)
            seen[full_url] = (title, entity, sub_entity)

    return [(t, url, e, s) for url, (t, e, s) in seen.items()]


def _parse_listing_html(
    html_content: str,
) -> list[tuple[str, str, str, Optional[str]]]:
    """
    Parse the DOU leiturajornal listing page and return a list of
    (title, full_url, entity, sub_entity).

    The listing page renders article cards shaped roughly as:

        <h5><a href="/web/dou/-/slug">TITLE</a></h5>
        <p>…excerpt…</p>
        Seção 1
          Entity
          Sub_entity (optional)
          Edição Nº 98 de 27/05/2026 - Pág. N
    """
    soup = BeautifulSoup(html_content, "lxml")
    results: list[tuple[str, str, str, Optional[str]]] = []

    for heading in soup.find_all(["h5", "h4", "h3"]):
        link = heading.find("a", href=re.compile(r"/web/dou/-/|/materia/"))
        if not link:
            continue

        title = link.get_text(strip=True)
        href = str(link.get("href", ""))
        full_url = href if href.startswith("http") else _BASE + href

        # Try to extract entity from the nearest surrounding text block
        entity, sub_entity = _entity_from_context(heading)
        results.append((title, full_url, entity, sub_entity))

    return results


def _entity_from_context(heading_tag: Tag) -> tuple[str, Optional[str]]:
    """
    Walk up the DOM to find a text block containing a 'Seção X' breadcrumb.
    Falls back to "Desconhecido" so scraping is never blocked.
    """
    # Check the immediate parent and grandparent for breadcrumb text
    for ancestor in [heading_tag.parent, heading_tag.parent and heading_tag.parent.parent]:
        if ancestor is None:
            continue
        text = ancestor.get_text("\n", strip=True)
        entity, sub_entity = _parse_breadcrumb_block(text)
        if entity != "Desconhecido":
            return entity, sub_entity
    return "Desconhecido", None


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _date_to_iso(date_str: str) -> str:
    """Convert DD-MM-AAAA → AAAA-MM-DD."""
    parts = date_str.split("-")
    if len(parts) == 3:
        return f"{parts[2]}-{parts[1]}-{parts[0]}"
    return date_str
