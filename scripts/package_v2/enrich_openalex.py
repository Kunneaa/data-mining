"""Package V2: tải metadata công khai (OpenAlex CC0, Crossref) theo DOI và tiêu đề; không dùng nhãn.

  python scripts/package_v2/enrich_openalex.py

1. OpenAlex theo DOI chuẩn. 2. Bài còn lại tìm trên Crossref theo tiêu đề, chỉ nhận khi độ giống >= 0.86.
3. OpenAlex theo DOI vừa tìm được; không có thì dùng bản ghi Crossref. Ghi METADATA_PATH sau mỗi 50 bài, chạy
lại thì chỉ tải bài còn thiếu; cả bước hơn một giờ. Kết quả đổi theo thời gian; file có abstract nên không đưa vào Git.
Đặt PACKAGE_V2_CONTACT=<email> nếu muốn khai địa chỉ liên hệ với hai API.
"""

import html
import json
import os
import re
import time
from collections import defaultdict
from difflib import SequenceMatcher

import requests
from papers import METADATA_PATH, load_papers, title_key

OPENALEX_URL, CROSSREF_URL = "https://api.openalex.org/works", "https://api.crossref.org/works"
OPENALEX_FIELDS = (
    "id,doi,title,publication_year,type,abstract_inverted_index,authorships,topics,keywords,concepts,"
    "cited_by_count,referenced_works_count"
)
DOIS_PER_REQUEST, PAPERS_PER_SAVE, MIN_TITLE_SIMILARITY = 45, 50, 0.86
MIN_INTERVAL, ATTEMPTS = 1.0, 5  # giây giữa hai truy vấn (mức công khai của Crossref), số lượt thử
CONTACT = {"mailto": os.environ["PACKAGE_V2_CONTACT"]} if "PACKAGE_V2_CONTACT" in os.environ else {}


def get_json(url: str, params: dict) -> dict:
    """JSON của một truy vấn, mỗi giây tối đa một lượt; quá tải hay lỗi mạng thì chờ theo Retry-After rồi thử lại."""
    for attempt in range(ATTEMPTS):
        time.sleep(MIN_INTERVAL)
        wait = 5.0 * 2**attempt
        try:
            response = requests.get(url, params=params | CONTACT, timeout=30)
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(wait)
            continue
        if response.status_code != requests.codes.too_many and response.status_code < 500:
            response.raise_for_status()
            return response.json()
        retry_after = response.headers.get("Retry-After", "")
        time.sleep(float(retry_after) if retry_after.isdigit() else wait)
    raise SystemExit(f"{url}: no answer after {ATTEMPTS} attempts; run again to continue")


def names(items: list[dict] | None) -> list[str]:
    return [item["display_name"] for item in items or [] if item.get("display_name")]


def openalex_record(work: dict) -> dict:
    positions = (work.get("abstract_inverted_index") or {}).items()
    words = sorted(((p, word) for word, places in positions for p in places), key=lambda x: x[0])
    concepts = [c for c in work.get("concepts") or [] if float(c.get("score", 0.0)) >= 0.3]
    return {
        "oa_type": work.get("type") or "",
        "abstract": " ".join(word for _, word in words),
        "oa_authors": names([a.get("author") or {} for a in work.get("authorships") or []]),
        "oa_topics": names(work.get("topics"))[:5],
        "oa_keywords": names(work.get("keywords"))[:10],
        "oa_concepts": names(concepts)[:10],
        "cited_by_count": int(work.get("cited_by_count") or 0),
        "referenced_works_count": int(work.get("referenced_works_count") or 0),
    }


def crossref_record(item: dict) -> dict:
    abstract = html.unescape(re.sub(r"<[^>]+>", " ", item.get("abstract") or ""))
    authors = [
        f"{a.get('given', '')} {a.get('family', '')}".strip() for a in item.get("author") or []
    ]
    return {
        "oa_type": item.get("type") or "",
        "abstract": re.sub(r"\s+", " ", abstract).strip(),
        "oa_authors": [name for name in authors if name],
        "cited_by_count": int(item.get("is-referenced-by-count") or 0),
        "referenced_works_count": int(item.get("references-count") or 0),
    }


def openalex_by_doi(ids_by_doi: dict[str, list[int]]) -> dict[str, dict]:
    """id bài -> bản ghi OpenAlex của DOI của nó."""
    found, dois = {}, list(ids_by_doi)
    for start in range(0, len(dois), DOIS_PER_REQUEST):
        wanted = "|".join(f"https://doi.org/{d}" for d in dois[start : start + DOIS_PER_REQUEST])
        params = {"filter": f"doi:{wanted}", "per-page": 100, "select": OPENALEX_FIELDS}
        for work in get_json(OPENALEX_URL, params).get("results") or []:
            doi = (work.get("doi") or "").lower().removeprefix("https://doi.org/").strip()
            found |= {str(i): openalex_record(work) for i in ids_by_doi.get(doi, [])}
    return found


def crossref_by_title(title: str) -> dict | None:
    """Bản ghi Crossref có tiêu đề giống nhất, nếu đủ giống."""
    key = title_key(title)
    query = re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z0-9\s\-]", " ", title)).strip()[:180]
    if len(key) < 8:
        return None
    items = get_json(CROSSREF_URL, {"query.title": query, "rows": 4})["message"]["items"]

    def similarity(item: dict) -> float:
        return SequenceMatcher(None, key, title_key((item.get("title") or [""])[0])).ratio()

    best = max(items, key=similarity, default=None)
    return best if best and similarity(best) >= MIN_TITLE_SIMILARITY else None


def merge(from_openalex: dict | None, from_crossref: dict) -> dict:
    """Bản ghi OpenAlex, bù abstract và tác giả từ Crossref khi trống."""
    if from_openalex is None:
        return from_crossref
    filled = {k: from_openalex[k] or from_crossref[k] for k in ("abstract", "oa_authors")}
    return from_openalex | filled


def main() -> None:
    table = load_papers(enriched=False).table
    cache = json.loads(METADATA_PATH.read_text("utf-8")) if METADATA_PATH.exists() else {}

    def save() -> None:
        METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        METADATA_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(f"{len(cache)} / {len(table)} papers have metadata", flush=True)

    ids_by_doi = defaultdict(list)
    for row in table.itertuples():
        if row.doi_clean and str(row.id) not in cache:
            ids_by_doi[row.doi_clean.lower()].append(row.id)
    cache |= openalex_by_doi(ids_by_doi)
    save()

    missing = [r for r in table.itertuples() if str(r.id) not in cache and not r.is_proceedings]
    for start in range(0, len(missing), PAPERS_PER_SAVE):
        items = {
            str(r.id): crossref_by_title(r.title_clean)
            for r in missing[start : start + PAPERS_PER_SAVE]
        }
        matched = {i: item for i, item in items.items() if item}
        new_dois = defaultdict(list)
        for paper_id, item in matched.items():
            new_dois[(item.get("DOI") or "").strip().lower()].append(paper_id)
        new_dois.pop("", None)
        works = openalex_by_doi(new_dois)
        cache |= {i: merge(works.get(i), crossref_record(item)) for i, item in matched.items()}
        save()


if __name__ == "__main__":
    main()
