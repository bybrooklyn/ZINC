# Web search and page reading for the model, December 2026

How current products put web pages in front of a model, and what zn's `web_search` / `fetch_url`
take from them. Read on 2026-12-08. Ideas only: no code was copied. Pages were treated as data.
"Not found" means no page we read confirmed it.

## What went wrong (owner's report, 2026-12-08)

Asked "can you search whats the newest LLM research", the model searched
`latest large language model research breakthrough arxiv` twice (n=10), then opened
`arxiv.org/list/cs.AI/recent`, a listing page. Three causes:

- The query had no time filter, and the model does not know today's date. "Latest" in the words
  does not make an engine return new pages.
- Nothing stood between the engine's hits and the model: listing, tag and login pages went
  through as they came, and so did a second identical search.
- fetch_url sent the page's text cut at the head (up to 32 KiB, ~8K tokens), not the part that
  answers the question. The line the owner saw, `[... cut: 300 of 3675 bytes shown]`, is the
  UI's 300-byte preview of the second search. The model saw all 3675 bytes.

DuckDuckGo also answered a second query two seconds after the first with HTTP 202 and its
`anomaly.js` bot page (seen 2026-12-08 from this machine). zn reported that as a bare
"HTTP 202".

## What others do

**Anthropic, web search and web fetch tools**
([search](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool),
[fetch](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-fetch-tool)).
- Search hits carry url, title and `page_age`. Citations are always on, each with a `cited_text`
  of up to 150 characters.
- Search takes `max_uses` and allowed or blocked domains. The `web_search_20260209` version
  lets the model write code that filters results before they enter the context.
- Fetch only opens URLs that already appeared in the conversation. It takes `max_content_tokens`
  (a cut), handles text, HTML and PDF but not JavaScript-rendered pages, and records `retrieved_at`.
- The multi-agent research post ([link](https://www.anthropic.com/engineering/multi-agent-research-system))
  says to start with short, broad queries and narrow down, because agents tend to write long,
  over-specific ones. Prefer primary sources over SEO farms, and scale effort to the question.

**OpenAI web search** ([guide](https://developers.openai.com/api/docs/guides/tools-web-search)).
- `search_context_size` is low, medium or high. Domain allow and block lists take up to 100 entries.
- `url_citation` annotations give the span and the url. All consulted sources can be returned
  apart from the cited ones.
- Reasoning models can `open_page` and `find_in_page`: they read part of a page, not all of it.
- Deep research's query planning: not found (the system card PDF did not read).

**Perplexity Search API** ([reference](https://docs.perplexity.ai/api-reference/search-post)).
- One call takes 1–5 queries. `max_tokens_per_page` caps the page text sent back.
- `search_recency_filter` is hour, day, week, month or year. Date ranges and a domain filter
  (with `-` to exclude) are also available.
- The snippet is query-relevant extracted text, not the page head. Results carry `date` and
  `last_updated`. How they chunk and rank: not found.

**LibreChat** ([docs](https://www.librechat.ai/docs/features/web_search)).
- The model writes the query, a provider searches (Serper, SearXNG, Tavily…), a scraper
  extracts the text (Firecrawl…), and a reranker (Jina, Cohere or none) keeps the passages that
  match.
- Only those passages reach the model. Pages that time out or block scraping are dropped.

**Open WebUI**: its docs pages returned 404 to us. Its pipeline (fetch the top pages, chunk,
retrieve by similarity or BM25) is not confirmed here.

**Jina DeepSearch**
([snippets and URL ranking](https://jina.ai/news/snippet-selection-and-url-ranking-in-deepsearch-deepresearch/)).
- Pages are cut into chunks and the passage closest to the query is kept, as contiguous
  original text. Short pages skip selection.
- URLs are ranked by frequency across queries, domain and path, title and snippet, and
  freshness. A blocklist applies, and only the top few per hostname are kept, for diversity.
- Their finding: without weights on the URLs, a model picks among them almost at random.

**Jina Reader** ([repo](https://github.com/jina-ai/reader)): `r.jina.ai/<url>` returns the
page as readable text or markdown. Headers pick a CSS target, keep or drop images, and move
links into a summary at the end. **Firecrawl**
([scrape](https://docs.firecrawl.dev/api-reference/endpoint/scrape)) does the same as a
service: `onlyMainContent` (on by default), include and exclude tags, markdown out.

**Main-text extraction.**
- Mozilla Readability ([source](https://github.com/mozilla/readability)) scores paragraphs by
  commas and length. Scores pass up to ancestors and are multiplied by one minus the link
  density. Class and id names push a node up (`article`, `content`, `main`, `post`, `story`…)
  or down (`comment`, `footer`, `sidebar`, `share`, `related`, `promo`, `-ad-`…). Unlikely nodes
  are removed unless they also look like content.
- jusText ([algorithm](https://github.com/miso-belica/jusText/blob/main/doc/algorithm.rst))
  marks a block as boilerplate when its link density is over 0.2, it is short, or it has few
  stopwords. Neighbours then settle the unclear blocks.
- trafilatura ([docs](https://trafilatura.readthedocs.io/)) trades precision against recall
  and takes dates from htmldate. Which meta tags htmldate reads: not confirmed here.
- Pages we read on 2026-12-08: an arXiv abstract carries `citation_date`, a news article
  `article:published_time` and JSON-LD `datePublished`, a blog post `og:updated_time` (epoch
  seconds) and a `<time datetime>`.

**Search backends**
- **SearXNG** ([API](https://docs.searxng.org/dev/search_api.html)): `/search?q=…&format=json`,
  plus categories, language and pageno. JSON must be enabled in `settings.yml`, or the request
  returns 403. The API page lists `time_range` as day, month or year, but the source also
  accepts week ([webadapter.py](https://github.com/searxng/searxng/blob/master/searx/webadapter.py)).
  The field names `results[].url, title, content, publishedDate` come from
  [result_types/_base.py](https://github.com/searxng/searxng/blob/master/searx/result_types/_base.py).
  `publishedDate` may be null.
- **Brave** ([web search](https://api-dashboard.search.brave.com/app/documentation/web-search/query)):
  the key goes in an `X-Subscription-Token` header. `freshness` takes pd, pw, pm or py, and
  `extra_snippets` returns up to 5 more excerpts. An LLM-context endpoint returns passages
  within a token budget
  ([docs](https://api-dashboard.search.brave.com/app/documentation/llm-context/get-started)).
- **Tavily** ([search](https://docs.tavily.com/documentation/api-reference/endpoint/search)):
  POST with `Authorization: Bearer`. Takes `time_range`, `max_results` and `chunks_per_source`,
  and `content` is already a query-relevant chunk.
- **Exa** ([search](https://docs.exa.ai/reference/search)): `highlights` returns per-URL
  passages steered by a query. Also `startPublishedDate`.
- **Kagi**: the page we read shows a POST JSON API with a Bearer token. Details not confirmed.
- **DuckDuckGo HTML** (what zn uses, no key): `df=d|w|m|y` and `YYYY-MM-DD..YYYY-MM-DD` filter
  by date. That syntax comes from a third-party doc ([SerpApi](https://serpapi.com/duckduckgo-light-api)),
  and our live check is under "Verified" below. Blocks show up as HTTP 202, 403 or 429, or as a
  200 page carrying `anomaly-modal` or `anomaly.js`.

## What zn adopts

1. **Specific queries with a time filter.**
   - The web_search description asks for short, specific queries: name the thing, add a source
     type ("paper", "release notes", "news") when it helps, and use `site:` for a known source.
   - For "newest", "latest" or "recent", set `recency` (day, week, month or year) instead of
     guessing a year. It maps to DDG `df=`, SearXNG `time_range` and Brave `freshness`.
   - The result header gives today's date, so a second query can name the year.
2. **Filter, dedupe and rerank hits before the model sees them.**
   - Fetch the full page of hits. Drop listing, index, tag, category, search, login and feed
     pages, and keep at most 2 per host.
   - Rerank with the engine's order as the prior plus BM25 of title and snippet against the
     query. Small bonuses go to a date and to a substantive snippet. A floor keeps filtering
     from ever emptying the list.
   - Say what was dropped.
3. **A repeated search costs nothing.** The same query again in a turn gets a pointer to its
   earlier result numbers.
4. **Readable main content.**
   - Read the title (`og:title`, then `<title>`), the published date (meta, JSON-LD, `<time>`)
     and the canonical URL from the raw page.
   - Inside the single `<article>`, `[itemprop=articleBody]` or `<main>`, strip script, nav,
     footer, aside, forms, hidden nodes and Readability-style unlikely class and id names, plus
     blocks whose text is mostly links.
   - Keep headings, paragraphs, list items, table rows and `<pre>`.
5. **Query-focused passages under a budget.**
   - Cut the page into sections at headings, and split long ones.
   - Rank the sections with BM25 against fetch_url's `query`, or the turn's last search query.
     Send the lead plus the best sections in page order, within about 1.5K tokens (6 KiB).
   - End with `[n more sections: §3 Methods, … — fetch_url with section=N]`.
   - Section numbers are ordinals of the page, so a re-fetch finds the same section without a cache.
6. **Listing pages say so.** A page that is mostly links gets a one-line note and its item
   titles, not a dump.
7. **One number per page across a turn.**
   - Every search hit and fetched page gets its `[n]` from one table per turn, keyed by
     canonical URL (lower-case host, no `www.`, no fragment, no `utm_*`).
   - The table (n, title, url, domain, date) is in the outcome for the server and UI. tool_end
     sources carry the same n.
   - The web_search and fetch_url descriptions ask for `[n]` right after the claim, only for
     sources used. The guard prompt is unchanged: the seeded tiny-model tool tests are pinned to
     its exact text, and rewording it changes their sampled tool calls. Bracketed footnote
     numbers in page text (`[9]`) are stripped so they cannot pass for citations.
8. **Backends behind config only.** In `<data>/search.json`: SearXNG URL (it may be on the LAN
   or Tailscale, so that one endpoint skips the private-address check and follows no redirects),
   Brave key, Tavily key. Nothing is on by default, keys never appear in tool text, and DDG
   stays the keyless default.
9. **DDG blocks are named.** A 202 or anomaly page reads "the search engine refused (rate
   limit)", not "HTTP 202".

Not adopted: embedding rerankers (no second model in RAM), JavaScript rendering, a page cache
across turns.

## Rate limits: how Unsloth Studio and ddgs get through (read 2026-12-08)

Source read, ideas only. Unsloth Studio is AGPL-3.0 and ddgs is MIT; no code was copied.

**Unsloth Studio**
- Its web search is `_web_search` in
  [studio/backend/core/inference/tools.py](https://github.com/unslothai/unsloth/blob/main/studio/backend/core/inference/tools.py),
  with `ddgs==9.14.4` pinned in `pyproject.toml`.
- It does not batch or pace queries itself. It asks ddgs for engine tiers: first
  `wikipedia, brave, duckduckgo, mojeek, startpage`, then `grokipedia, google, yahoo` only if
  the first tier found nothing beyond Wikipedia. Engines in neither tier are never contacted.
- Each engine's connect time is capped at 10 s, because one blocked engine used to spend the
  whole tool budget before tier 2 ran (their #15143). Results from slower engines that arrive
  after the first answer are kept.
- After text searches fail, image lookups pause for 120 s so they do not add to the rate
  limiting. ddgs's "No results found" exception is reported as an empty search, not an error.
- Rate limits get their own message: "the search engines are rate limiting this machine.
  Wait a minute before searching again, or read a known page directly."
- It patches ddgs's Yahoo parser for a page layout ddgs read as empty.

**ddgs** ([deedy5/ddgs](https://github.com/deedy5/ddgs), `ddgs/ddgs.py`, `base.py`,
`http_client.py`, `engines/*.py`)
- It is a metasearch library. One query runs on several engines at once, in batches of
  min(providers, max_results/10 + 1). It stops as soon as it has enough results, and only one
  engine per upstream provider is used (its DuckDuckGo engine counts as "bing").
- Engine order is shuffled on every call, with Wikipedia (priority 2) first.
- What gets it past bot checks is mostly its HTTP client: `primp` with
  `impersonate="random"` and `impersonate_os="random"`. That copies a browser's TLS and
  HTTP/2 fingerprint and headers. There is no sleep, no backoff and no per-host pacing in ddgs.
- Its DuckDuckGo engine POSTs the html form (`q`, `b`, `l`, `df`) to html.duckduckgo.com.
- Its Wikipedia engine calls `opensearch` (one title), then the extract API for that article.
  Brave, Mojeek and Startpage are scraped from their HTML pages.

**What this machine got on 2026-12-08 (one request each, generic User-Agent)**
- DuckDuckGo html: the 202 bot page all afternoon. About five hours after the first block it
  answered again (200, 10 results).
- Wikipedia's opensearch API: answered.
- Mojeek: a "Captcha" page.
- Brave's HTML search: answered, but the markup is Svelte with hashed class names, and links go
  through /go/ redirects. Brave's own API has a free tier, and zn already supports it.
- Public SearXNG: none of 13 well-rated instances from searx.space answered a JSON request.
  Seven returned 429 Too Many Requests, and six a bot check (Anubis, "browser verification
  required") or 403. searx.space lists uptime and search success but not whether JSON is enabled.

**What zn takes**
- **A chain, not a retry.** Engines in order: the owner's backend (search.json), DuckDuckGo
  html, DuckDuckGo lite, public SearXNG instances, Wikipedia. A refusal moves to the next engine
  at once, and the refusing host rests 30 s, doubling to 10 min.
- **Pacing per host, for the whole process.** Two requests to one host are at least 2 s apart
  (DuckDuckGo), 10 s (a public instance) or 1 s (Wikipedia). A reply's parallel searches queue
  for their turns rather than arriving together. A turn more than 10 s off skips the host.
- **Public instances are a fallback.** The list comes from searx.space at most daily, cached,
  and kept to clear-web https instances with search success >= 90 % and weekly uptime >= 95 %.
  At most two are tried per search, in random order, under an honest User-Agent. One that
  refuses or answers with a page instead of JSON is skipped for a day, recorded in the cache.
  Given the measurement above, expect this tier to help rarely. The owner's own instance is
  the real fix.
- **Not taken:** browser impersonation (zn's HTTP client sends its own TLS and a plain,
  honest User-Agent), scraping Brave, Mojeek or Startpage HTML (fragile, and they block or
  sell an API), and Google or Yahoo.

## Verified

- DDG `df=`: **unverified.** On 2026-12-08 an unfiltered query returned 200 with 10 hits.
  The same query with `df=m` two seconds later, and with `df=w` about 25 minutes later, both
  got the 202 bot page. zn sends `df=` as the third-party docs describe, and reports a refusal
  as one.
- DDG blocks quickly. Two queries two seconds apart were enough, so each repeated or vague
  search costs real results. On the owner's machine SearXNG is the steadier backend.
- SearXNG `time_range` (day, week, month, year) and its field names: read in its source (links above).
