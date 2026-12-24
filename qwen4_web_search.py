"""Search providers for the Qwen4 Responses service."""

from dataclasses import dataclass
import os
import re
from urllib.parse import urlsplit
from urllib.request import getproxies


SEARCH_TYPES = {"web_search", "web_search_preview"}


@dataclass(frozen=True)
class WebSearchSettings:
    enabled: bool = True
    provider: str = "auto"
    tavily_api_key: str = ""
    max_results: int = 4
    max_calls: int = 2
    timeout_seconds: int = 8

    @classmethod
    def from_config(cls, data):
        defaults = cls()
        if not isinstance(data, dict):
            raise ValueError("web_search must be a mapping")
        for key, value in data.items():
            if key not in vars(defaults) or type(value) is not type(getattr(defaults, key)):
                raise ValueError(f"Invalid web_search setting: {key}")
        settings = cls(**data)
        if settings.provider not in {"auto", "ddgs", "tavily"}:
            raise ValueError("web_search.provider must be auto, ddgs or tavily")
        if not 1 <= settings.max_results <= 10 or not 1 <= settings.max_calls <= 10:
            raise ValueError("web_search.max_results and max_calls must be between 1 and 10")
        if not 1 <= settings.timeout_seconds <= 120:
            raise ValueError("web_search.timeout_seconds must be between 1 and 120")
        return settings


class SearchError(RuntimeError):
    pass


def allowed_domains(tool):
    filters = tool.get("filters")
    if filters is None:
        return ()
    if not isinstance(filters, dict) or not isinstance(filters.get("allowed_domains", []), list):
        raise ValueError("web_search filters.allowed_domains must be an array of domains")
    domains = []
    for value in filters.get("allowed_domains", []):
        if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9.-]+", value):
            raise ValueError("web_search allowed_domains must contain bare domains")
        domains.append(value.rstrip(".").lower())
    return tuple(domains)


class WebSearch:
    def __init__(self, settings):
        self.settings = settings

    def search(self, query, domains=(), *, index_only=False):
        if not isinstance(query, str) or not 1 <= len(query.strip()) <= 400:
            raise SearchError("Search query must be between 1 and 400 characters")
        key = self.settings.tavily_api_key.strip() or os.getenv("TAVILY_API_KEY", "").strip()
        provider = self.settings.provider
        # The keyless backend queries public search indexes. When Codex has
        # disabled live web access, do not pass its query to Tavily's retrieval.
        if provider == "tavily" and index_only:
            raise SearchError("This request requires indexed search. Use the ddgs or auto provider.")
        if provider == "tavily" and not key:
            raise SearchError("Tavily requires a server-side API key")
        methods = []
        if provider in {"auto", "ddgs"}:
            methods.append(("ddgs", self._ddgs))
        if provider in {"auto", "tavily"} and key and not index_only:
            methods.append(("tavily", lambda q, domains: self._tavily(q, domains, key)))
        failures = []
        succeeded = False
        for name, search in methods:
            try:
                results = self._normalize(search(query.strip(), domains), domains)
                if results:
                    return name, results
                succeeded = True
            except Exception as error:
                # SDK errors can contain URLs, credentials or the query.
                failures.append(f"{name}: {type(error).__name__}")
        if succeeded:
            return None, []
        raise SearchError("Search providers unavailable (" + "; ".join(failures) + ")")

    def _ddgs(self, query, domains):
        from ddgs import DDGS

        if domains:
            query += " (" + " OR ".join(f"site:{domain}" for domain in domains) + ")"
        proxies = getproxies()
        proxy = os.getenv("DDGS_PROXY") or proxies.get("https") or proxies.get("http")
        return DDGS(proxy=proxy, timeout=self.settings.timeout_seconds).text(
            query, max_results=self.settings.max_results,
        )

    def _tavily(self, query, domains, key):
        from tavily import TavilyClient

        options = {"include_domains": list(domains)} if domains else {}
        result = TavilyClient(api_key=key).search(
            query, search_depth="basic", max_results=self.settings.max_results,
            include_raw_content=False, timeout=self.settings.timeout_seconds, **options,
        )
        return result.get("results", [])

    def _normalize(self, rows, domains):
        hits = []
        seen = set()
        for row in rows:
            url = row.get("url") or row.get("href")
            if not isinstance(url, str) or not 1 <= len(url) <= 2048 or url in seen:
                continue
            try:
                parsed = urlsplit(url)
            except ValueError:
                continue
            host = parsed.hostname or ""
            if parsed.scheme not in {"https", "http"} or not host or parsed.username is not None:
                continue
            if domains and not any(host == domain or host.endswith("." + domain) for domain in domains):
                continue
            seen.add(url)
            hits.append({
                "title": str(row.get("title") or "")[:250],
                "url": url,
                "snippet": str(row.get("content") or row.get("body") or "")[:600],
            })
            if len(hits) == self.settings.max_results:
                break
        return hits
