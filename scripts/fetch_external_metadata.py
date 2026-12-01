"""Lấy abstract, TLDR, fields-of-study và embedding SPECTER2 cho MỌI bài (train + test như nhau).

Chạy một lần từ gốc repo (cần mạng):  uv run python scripts/fetch_external_metadata.py
Chỉ gửi DOI / paper-id Semantic Scholar (không gửi tiêu đề, nhãn hay thông tin cá nhân); bài
CEUR không có DOI nên không tra.
Ghi vào artifacts/external/ và resume được (bỏ qua bài đã có):
  s2_papers.jsonl   Semantic Scholar Graph API: paperId, title, abstract, tldr, fieldsOfStudy,
                    s2FieldsOfStudy, externalIds, embedding.specter_v2 (768-d, tính trên title+abstract)
  openalex.jsonl    OpenAlex: title, abstract (dựng từ abstract_inverted_index), topics, keywords
  crossref.jsonl    Crossref: abstract (JATS) cho bài còn thiếu abstract
Mỗi dòng có `id` (id cuộc thi) và `title_sim` (độ khớp tiêu đề trả về với tiêu đề gốc); pipeline
chỉ dùng bản ghi khớp tiêu đề (DOI dùng chung giữa các bài khác nhau bị loại theo cách này).
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

from paper_priority.modules.preprocessing import load_and_clean_data
from paper_priority.shared.config import ARTIFACTS_DIR, DATA_DIR

OUT_DIR = Path(ARTIFACTS_DIR) / "external"
UA = {"User-Agent": "paper-priority-coursework/0.1 (offline research cache)"}
S2_FIELDS = "title,abstract,tldr,fieldsOfStudy,s2FieldsOfStudy,externalIds,embedding.specter_v2"
S2_BATCH = 100


def norm_title(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def title_sim(a: str, b: str) -> float:
    return round(SequenceMatcher(None, norm_title(a), norm_title(b)).ratio(), 4)


def http_json(url: str, body: dict | None = None, tries: int = 10) -> object:
    """GET/POST JSON với backoff cho 429/5xx; trả None nếu 404."""
    data = json.dumps(body).encode() if body is not None else None
    headers = dict(UA, **({"Content-Type": "application/json"} if data else {}))
    for attempt in range(tries):
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            if err.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == tries - 1:
                raise
        time.sleep(min(120.0, 5.0 * 2**attempt))
    return None


def load_jsonl(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    return {rec["id"]: rec for rec in map(json.loads, path.read_text().splitlines())}


def append_jsonl(path: Path, recs: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def s2_key(doi: str) -> str | None:
    m = re.search(r"semanticscholar\.org/paper/([0-9a-f]{40})", doi)
    if m:
        return m.group(1)
    return f"DOI:{doi}" if doi.startswith("10.") else None


def _s2_record(pid: int, title: str, item: dict | None) -> dict:
    if not item:
        return {"id": pid, "found": False}
    emb = (item.get("embedding") or {}).get("vector")
    tldr = (item.get("tldr") or {}).get("text")
    return {
        "id": pid,
        "found": True,
        "paperId": item.get("paperId"),
        "title": item.get("title"),
        "title_sim": title_sim(title, item.get("title") or ""),
        "abstract": item.get("abstract"),
        "tldr": tldr,
        "fieldsOfStudy": item.get("fieldsOfStudy"),
        "s2FieldsOfStudy": [f.get("category") for f in item.get("s2FieldsOfStudy") or []],
        "externalIds": item.get("externalIds"),
        "specter_v2": emb,
    }


def fetch_s2(papers: list[tuple[int, str, str]], path: Path) -> None:
    done = load_jsonl(path)
    todo = [p for p in papers if p[0] not in done and s2_key(p[2])]
    url = f"https://api.semanticscholar.org/graph/v1/paper/batch?fields={S2_FIELDS}"
    for st in range(0, len(todo), S2_BATCH):
        chunk = todo[st : st + S2_BATCH]
        items = http_json(url, {"ids": [s2_key(doi) for _, _, doi in chunk]}) or [None] * len(chunk)
        append_jsonl(
            path, [_s2_record(pid, t, it) for (pid, t, _), it in zip(chunk, items, strict=True)]
        )
        print(f"s2 batch {st // S2_BATCH + 1}/{-(-len(todo) // S2_BATCH)}", flush=True)
        time.sleep(3.0)  # S2 không key: pool chung, giữ < 1 req/s


def openalex_abstract(inv: dict | None) -> str | None:
    if not inv:
        return None
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)


def fetch_openalex(dois: dict[int, tuple[str, str]], path: Path) -> None:
    done = load_jsonl(path)
    todo = [(pid, t, d) for pid, (t, d) in dois.items() if pid not in done]
    sel = "id,doi,display_name,abstract_inverted_index,topics,keywords"
    for st in range(0, len(todo), 40):
        chunk = todo[st : st + 40]
        flt = "doi:" + "|".join(d for _, _, d in chunk)
        q = urllib.parse.urlencode({"filter": flt, "per-page": 50, "select": sel})
        res = http_json(f"https://api.openalex.org/works?{q}") or {}
        by_doi = {
            str(w.get("doi", "")).lower().removeprefix("https://doi.org/"): w
            for w in res.get("results", [])
        }
        recs = []
        for pid, title, doi in chunk:
            w = by_doi.get(doi.lower())
            recs.append(
                {"id": pid, "found": False}
                if not w
                else {
                    "id": pid,
                    "found": True,
                    "openalex_id": w.get("id"),
                    "title": w.get("display_name"),
                    "title_sim": title_sim(title, w.get("display_name") or ""),
                    "abstract": openalex_abstract(w.get("abstract_inverted_index")),
                    "topics": [t.get("display_name") for t in w.get("topics") or []],
                    "keywords": [k.get("display_name") for k in w.get("keywords") or []],
                }
            )
        append_jsonl(path, recs)
        print(f"openalex {st + len(chunk)}/{len(todo)}", flush=True)
        time.sleep(0.5)


def fetch_crossref(dois: dict[int, tuple[str, str]], path: Path) -> None:
    done = load_jsonl(path)
    for i, (pid, (title, doi)) in enumerate(d for d in dois.items() if d[0] not in done):
        res = http_json(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}")
        msg = (res or {}).get("message") or {}
        got = (msg.get("title") or [""])[0]
        abstract = re.sub(r"<[^>]+>", " ", msg.get("abstract") or "")
        abstract = re.sub(r"\s+", " ", abstract).strip() or None
        rec = {"id": pid, "found": bool(msg), "title": got, "title_sim": title_sim(title, got)}
        append_jsonl(path, [dict(rec, abstract=abstract)])
        if i % 50 == 0:
            print(f"crossref {i + 1}", flush=True)
        time.sleep(0.2)


def _best_dois(full, s2: dict[int, dict]) -> dict[int, tuple[str, str]]:
    """DOI để tra OpenAlex/Crossref: DOI gốc, hoặc DOI S2 trả về cho bài có URL Semantic Scholar."""
    out = {}
    for pid, title, doi in zip(
        full["id"], full["clean_title"], full["doi"].astype(str), strict=True
    ):
        if doi.startswith("10."):
            out[int(pid)] = (title, doi)
            continue
        rec = s2.get(int(pid)) or {}
        ext = (rec.get("externalIds") or {}).get("DOI")
        if ext and rec.get("title_sim", 0.0) >= 0.9:
            out[int(pid)] = (title, ext)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = Path(DATA_DIR)
    full, _ = load_and_clean_data(
        str(data / "train.csv"), str(data / "Test.csv"), str(data / "Submission.csv")
    )
    papers = list(
        zip(full["id"].astype(int), full["clean_title"], full["doi"].astype(str), strict=True)
    )
    s2_path = OUT_DIR / "s2_papers.jsonl"
    fetch_s2(papers, s2_path)
    dois = _best_dois(full, load_jsonl(s2_path))
    fetch_openalex(dois, OUT_DIR / "openalex.jsonl")
    have = {
        pid
        for src in ("s2_papers.jsonl", "openalex.jsonl")
        for pid, rec in load_jsonl(OUT_DIR / src).items()
        if rec.get("abstract") and rec.get("title_sim", 0.0) >= 0.9
    }
    fetch_crossref({k: v for k, v in dois.items() if k not in have}, OUT_DIR / "crossref.jsonl")
    print("done", {p.name: len(load_jsonl(p)) for p in OUT_DIR.glob("*.jsonl")})


if __name__ == "__main__":
    main()
