"""
Scrape public official product pages for ethical CW1 web enrichment.

The script reads manually matched official product URLs, checks domain and
robots.txt guidance, politely requests public pages, and extracts lightweight
product positioning evidence for report triangulation.
"""

from __future__ import annotations

import csv
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from bs4 import BeautifulSoup


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
INPUT_TEMPLATE = OUTPUT_DIR / "official_product_urls_template.csv"
PRODUCT_OUTPUT = OUTPUT_DIR / "web_enrichment_products.csv"
SOURCE_LOG_OUTPUT = OUTPUT_DIR / "web_enrichment_source_log.csv"
FIELD_DICTIONARY_OUTPUT = OUTPUT_DIR / "web_enrichment_field_dictionary.csv"

USER_AGENT = (
    "IFB214TC-Academic-Enrichment-Bot/1.0 "
    "(educational non-commercial use)"
)
TIMEOUT_SECONDS = 20
REQUEST_SLEEP_SECONDS = 2.0
RETRY_SLEEP_SECONDS = 3.0
MAX_RETRIES = 2

ALLOWED_DOMAINS = {
    "drunkelephant.com",
    "www.drunkelephant.com",
    "tatcha.com",
    "www.tatcha.com",
    "theordinary.com",
    "www.theordinary.com",
}

CATEGORY_KEYWORDS = [
    "eye cream",
    "exfoliant",
    "exfoliating",
    "peeling solution",
    "cleanser",
    "mask",
    "toner",
    "sunscreen",
    "moisturizer",
    "cream",
    "serum",
    "oil",
]

CATEGORY_NORMALIZATION = {
    "exfoliating": "exfoliant",
    "peeling solution": "exfoliant",
}

CLAIM_KEYWORDS = [
    "hydrate",
    "brighten",
    "smooth",
    "firm",
    "barrier",
    "glow",
    "pore",
    "calm",
    "repair",
    "nourish",
    "radiance",
    "texture",
    "anti-aging",
    "fine lines",
]

CONCERN_KEYWORDS = [
    "skin concern",
    "concern",
    "for dry skin",
    "dullness",
    "uneven texture",
    "pores",
    "sensitivity",
    "blemishes",
]

INGREDIENT_KEYWORDS = [
    "ingredients",
    "key ingredients",
    "formulated with",
    "contains",
    "vitamin",
    "peptide",
    "acid",
    "ceramide",
    "niacinamide",
    "hyaluronic",
]

PRODUCT_OUTPUT_COLUMNS = [
    "brand_name",
    "product_id",
    "product_name_from_sephora",
    "source_url",
    "collection_time_sgt",
    "http_status",
    "robots_check_status",
    "page_title",
    "official_product_name",
    "listed_price_text",
    "meta_description",
    "product_category_guess",
    "key_claims_text",
    "target_concerns_text",
    "hero_ingredients_text",
    "scrape_success",
    "scrape_notes",
]

SOURCE_LOG_COLUMNS = [
    "brand_name",
    "product_name_from_sephora",
    "source_url",
    "collection_time_sgt",
    "domain",
    "http_status",
    "robots_check_status",
    "scrape_success",
    "error_message",
]


@dataclass
class RobotsDecision:
    status: str
    allowed: bool


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def collection_time_sgt() -> str:
    return datetime.now(ZoneInfo("Asia/Singapore")).strftime("%Y-%m-%d %H:%M:%S SGT")


def clean_text(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", value).strip()


def truncate(value: str, max_chars: int) -> str:
    value = clean_text(value)
    return value[:max_chars].rstrip()


def get_meta_content(soup: BeautifulSoup, *selectors: tuple[str, str]) -> str:
    for attr_name, attr_value in selectors:
        tag = soup.find("meta", attrs={attr_name: attr_value})
        if tag and tag.get("content"):
            return clean_text(tag["content"])
    return ""


def visible_text_candidates(soup: BeautifulSoup) -> list[str]:
    selectors = ["h1", "h2", "h3", "p", "li", "span", "div"]
    candidates: list[str] = []
    seen: set[str] = set()
    for tag in soup.find_all(selectors):
        text = clean_text(tag.get_text(" ", strip=True))
        if 20 <= len(text) <= 350 and text.lower() not in seen:
            seen.add(text.lower())
            candidates.append(text)
    return candidates


def keyword_extract(candidates: Iterable[str], keywords: list[str], max_chars: int) -> str:
    matches: list[str] = []
    seen: set[str] = set()
    for text in candidates:
        text_lower = text.lower()
        if any(keyword in text_lower for keyword in keywords):
            normalized = clean_text(text)
            if normalized.lower() not in seen:
                seen.add(normalized.lower())
                matches.append(normalized)
        if len(" | ".join(matches)) >= max_chars:
            break
    return truncate(" | ".join(matches), max_chars)


def infer_category(
    page_title: str,
    official_name: str,
    sephora_product_name: str,
    page_text: str,
) -> str:
    high_confidence_text = f"{sephora_product_name} {official_name} {page_title}".lower()
    for category in CATEGORY_KEYWORDS:
        if category in high_confidence_text:
            return CATEGORY_NORMALIZATION.get(category, category)

    page_text_sample = page_text[:2000].lower()
    for category in CATEGORY_KEYWORDS:
        if category in page_text_sample:
            return CATEGORY_NORMALIZATION.get(category, category)
    return "unknown"


def extract_prices(page_text: str) -> str:
    prices = re.findall(r"\$\s?\d+(?:\.\d{2})?", page_text)
    unique_prices: list[str] = []
    seen: set[str] = set()
    for price in prices:
        normalized = re.sub(r"\s+", "", price)
        if normalized not in seen:
            seen.add(normalized)
            unique_prices.append(price)
        if len(unique_prices) == 3:
            break
    return " | ".join(unique_prices)


def validate_url(source_url: str) -> tuple[bool, str, str]:
    parsed = urlparse(source_url)
    domain = parsed.netloc.lower()
    if parsed.scheme not in {"http", "https"}:
        return False, domain, "URL must use http or https."
    if domain not in ALLOWED_DOMAINS:
        return False, domain, f"Domain is not in the allowed official domain list: {domain}"
    return True, domain, ""


def robots_allowed(source_url: str) -> RobotsDecision:
    parsed = urlparse(source_url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    parser = RobotFileParser()
    parser.set_url(robots_url)
    try:
        parser.read()
        if parser.can_fetch(USER_AGENT, source_url):
            return RobotsDecision(status="allowed", allowed=True)
        return RobotsDecision(status="disallowed", allowed=False)
    except Exception as exc:  # robotparser may raise for network and parse issues.
        logging.warning("robots.txt unavailable for %s: %s", source_url, exc)
        return RobotsDecision(status="unavailable", allowed=True)


def fetch_url(source_url: str) -> tuple[int | None, str, str]:
    headers = {"User-Agent": USER_AGENT}
    last_error = ""
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = requests.get(source_url, headers=headers, timeout=TIMEOUT_SECONDS)
            time.sleep(REQUEST_SLEEP_SECONDS)
            return response.status_code, response.text, ""
        except requests.RequestException as exc:
            last_error = str(exc)
            logging.warning(
                "Request failed for %s on attempt %s/%s: %s",
                source_url,
                attempt + 1,
                MAX_RETRIES + 1,
                exc,
            )
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_SLEEP_SECONDS)
    return None, "", last_error


def product_name_from_title(page_title: str) -> str:
    if not page_title:
        return ""
    return clean_text(re.split(r"\s+[|–-]\s+", page_title, maxsplit=1)[0])


def is_generic_heading(text: str) -> bool:
    text_lower = clean_text(text).lower()
    generic_fragments = [
        "promotional terms",
        "terms & conditions",
        "clinical formulations with integrity",
        "privacy policy",
        "customer service",
        "sign in",
    ]
    return any(fragment in text_lower for fragment in generic_fragments)


def parse_product_page(html: str, sephora_product_name: str) -> dict[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    page_title = clean_text(soup.title.get_text(" ", strip=True)) if soup.title else ""
    meta_description = get_meta_content(
        soup,
        ("name", "description"),
        ("property", "og:description"),
    )
    og_title = get_meta_content(soup, ("property", "og:title"))
    h1 = soup.find("h1")
    official_product_name = clean_text(h1.get_text(" ", strip=True)) if h1 else ""
    if not official_product_name or is_generic_heading(official_product_name):
        official_product_name = og_title
    if not official_product_name or is_generic_heading(official_product_name):
        official_product_name = product_name_from_title(page_title)

    page_text = clean_text(soup.get_text(" ", strip=True))
    candidates = visible_text_candidates(soup)

    return {
        "page_title": page_title,
        "official_product_name": official_product_name,
        "listed_price_text": extract_prices(page_text),
        "meta_description": meta_description,
        "product_category_guess": infer_category(
            page_title,
            official_product_name,
            sephora_product_name,
            page_text,
        ),
        "key_claims_text": keyword_extract(candidates, CLAIM_KEYWORDS, 500),
        "target_concerns_text": keyword_extract(candidates, CONCERN_KEYWORDS, 300),
        "hero_ingredients_text": keyword_extract(candidates, INGREDIENT_KEYWORDS, 500),
    }


def empty_product_record(row: pd.Series, now: str, source_url: str) -> dict[str, object]:
    return {
        "brand_name": row.get("brand_name", ""),
        "product_id": row.get("product_id", ""),
        "product_name_from_sephora": row.get("product_name", ""),
        "source_url": source_url,
        "collection_time_sgt": now,
        "http_status": "",
        "robots_check_status": "",
        "page_title": "",
        "official_product_name": "",
        "listed_price_text": "",
        "meta_description": "",
        "product_category_guess": "unknown",
        "key_claims_text": "",
        "target_concerns_text": "",
        "hero_ingredients_text": "",
        "scrape_success": False,
        "scrape_notes": "",
    }


def field_missing_notes(parsed_fields: dict[str, str]) -> str:
    missing = [
        field
        for field, value in parsed_fields.items()
        if field != "product_category_guess" and not clean_text(value)
    ]
    if not missing:
        return "Scrape completed; all target fields populated."
    return "Scrape completed; missing fields: " + ", ".join(missing)


def write_field_dictionary() -> None:
    rows = [
        ("brand_name", "Brand name from the Sephora analysis dataset.", "Sephora dataset", "Restricted to Drunk Elephant, Tatcha, and The Ordinary."),
        ("product_id", "Sephora product identifier used to link reviews and products.", "Sephora dataset", "Retained for traceability to the core analysis."),
        ("product_name_from_sephora", "Product name as recorded in the Sephora dataset.", "Sephora dataset", "Used for manual matching to official brand pages."),
        ("source_url", "Public official brand product page URL used for enrichment.", "Manual URL matching", "Only official brand domains are permitted."),
        ("collection_time_sgt", "Date and time when the page was collected, recorded in Singapore Time.", "Scrape metadata", "Format: YYYY-MM-DD HH:MM:SS SGT."),
        ("official_product_name", "Product name extracted from the official page, usually from the h1 heading or og:title metadata.", "Official webpage extraction", "Used to verify manual URL matching."),
        ("listed_price_text", "Up to three unique price strings detected on the official page.", "Official webpage extraction", "Extracted with a dollar-price regular expression."),
        ("meta_description", "Page-level description from HTML metadata.", "Official webpage extraction", "Useful as a concise official positioning statement."),
        ("product_category_guess", "Heuristic product category inferred from page title, product name, and page text.", "Derived field", "Categories include serum, moisturizer, cleanser, cream, toner, mask, oil, exfoliant, sunscreen, and eye cream."),
        ("key_claims_text", "Short official-page text snippets related to benefits or product claims.", "Official webpage extraction", "Keyword-based extraction; capped at 500 characters."),
        ("target_concerns_text", "Short official-page text snippets related to skin concerns or intended use cases.", "Official webpage extraction", "Keyword-based extraction; capped at 300 characters."),
        ("hero_ingredients_text", "Short official-page text snippets related to key ingredients or formula components.", "Official webpage extraction", "Keyword-based extraction; capped at 500 characters."),
        ("robots_check_status", "Result of the robots.txt access check before page collection.", "Scrape metadata", "Values include allowed, disallowed, unavailable, invalid_url, and request_failed."),
        ("scrape_success", "Boolean flag indicating whether the product page was successfully fetched and parsed.", "Scrape metadata", "False for invalid URLs, robots disallowance, failed requests, or parsing errors."),
    ]
    with FIELD_DICTIONARY_OUTPUT.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["field_name", "definition", "source_type", "example_or_notes"])
        writer.writerows(rows)


def main() -> None:
    configure_logging()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_TEMPLATE.exists():
        raise FileNotFoundError(
            f"Input template not found: {INPUT_TEMPLATE}. Run 01_prepare_target_products.py first."
        )

    template = pd.read_csv(INPUT_TEMPLATE, dtype=str).fillna("")
    rows_to_scrape = template[template["source_url"].str.strip().ne("")].copy()
    logging.info("Found %s rows with source_url values.", len(rows_to_scrape))

    product_records: list[dict[str, object]] = []
    log_records: list[dict[str, object]] = []

    for _, row in rows_to_scrape.iterrows():
        source_url = row["source_url"].strip()
        now = collection_time_sgt()
        record = empty_product_record(row, now, source_url)
        is_valid, domain, validation_error = validate_url(source_url)
        error_message = ""

        if not is_valid:
            record["robots_check_status"] = "invalid_url"
            record["scrape_notes"] = validation_error
            error_message = validation_error
            logging.warning("Skipping invalid URL: %s", validation_error)
        else:
            robots = robots_allowed(source_url)
            record["robots_check_status"] = robots.status
            if not robots.allowed:
                record["scrape_notes"] = "Skipped because robots.txt disallowed access."
                error_message = record["scrape_notes"]
                logging.warning("Skipping robots-disallowed URL: %s", source_url)
            else:
                logging.info("Fetching official page: %s", source_url)
                http_status, html, request_error = fetch_url(source_url)
                record["http_status"] = http_status if http_status is not None else ""
                if request_error:
                    record["robots_check_status"] = (
                        record["robots_check_status"] or "request_failed"
                    )
                    record["scrape_notes"] = request_error
                    error_message = request_error
                elif http_status is None or http_status >= 400:
                    record["scrape_notes"] = f"Request returned HTTP status {http_status}."
                    error_message = record["scrape_notes"]
                else:
                    try:
                        parsed_fields = parse_product_page(
                            html,
                            str(row.get("product_name", "")),
                        )
                        record.update(parsed_fields)
                        record["scrape_success"] = True
                        record["scrape_notes"] = field_missing_notes(parsed_fields)
                    except Exception as exc:
                        record["scrape_notes"] = f"HTML parsing failed: {exc}"
                        error_message = str(exc)
                        logging.exception("Parsing failed for %s", source_url)

        product_records.append(record)
        log_records.append(
            {
                "brand_name": record["brand_name"],
                "product_name_from_sephora": record["product_name_from_sephora"],
                "source_url": source_url,
                "collection_time_sgt": now,
                "domain": domain,
                "http_status": record["http_status"],
                "robots_check_status": record["robots_check_status"],
                "scrape_success": record["scrape_success"],
                "error_message": error_message,
            }
        )

    pd.DataFrame(product_records, columns=PRODUCT_OUTPUT_COLUMNS).to_csv(
        PRODUCT_OUTPUT, index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(log_records, columns=SOURCE_LOG_COLUMNS).to_csv(
        SOURCE_LOG_OUTPUT, index=False, encoding="utf-8-sig"
    )
    write_field_dictionary()

    logging.info("Wrote %s", PRODUCT_OUTPUT)
    logging.info("Wrote %s", SOURCE_LOG_OUTPUT)
    logging.info("Wrote %s", FIELD_DICTIONARY_OUTPUT)


if __name__ == "__main__":
    main()
