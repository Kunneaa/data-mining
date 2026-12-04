"""Corpus DAPT (N60): tiêu đề DBLP của danh sách venue cố định, ghi trước ở Log vault 04/12.

Lấy từ dump chính thức của DBLP (API tìm kiếm chặn client tự động), nên không gửi gì của project ra ngoài:
  curl -o DIR/dblp.xml.gz https://dblp.org/xml/dblp.xml.gz        # ~1,1 GB, md5 ở dblp.xml.gz.md5
  uv run python scripts/fetch_dblp_titles.py DIR/dblp.xml.gz DIR/corpus.txt
Chỉ giữ bản hội nghị (`<inproceedings>`, key `conf/<venue>/…`) của VENUES, mọi năm; tiêu đề bỏ thẻ, giải
entity, bỏ dấu chấm cuối; trùng tiêu đề (so dạng chuẩn hoá) bỏ. Ghi `corpus.txt` (một tiêu đề một dòng,
xếp theo chữ cái) và `corpus.json` (số bài theo venue, sha256 của dump và corpus). Tiêu đề train + test
được cộng vào ở `ft_tapt`, không ở đây.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

VENUES = (
    "kr",
    "lpnmr",
    "lics",
    "cav",
    "iclp",
    "jelia",
    "lpar",
    "cade",
    "ijcar",
    "csl",
    "fossacs",
    "concur",
    "tacas",
    "fmcad",
)
START = re.compile(r'<inproceedings\b[^>]*\bkey="conf/([^/"]+)/')
END = "</inproceedings>"
TITLE = re.compile(r"<title>(.*?)</title>", re.S)
TAG = re.compile(r"<[^>]+>")


def norm_title(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def clean_title(raw: str) -> str:
    """Tiêu đề trong XML → văn bản thuần cho MLM: bỏ thẻ (<i>, <sub>…), giải entity, bỏ dấu chấm cuối."""
    text = " ".join(html.unescape(TAG.sub("", raw)).split())
    return text.removesuffix(".").strip()


def venue_titles(lines: Iterable[str], venues: Iterable[str] = VENUES) -> list[tuple[str, str]]:
    """(venue, tiêu đề) của mọi `<inproceedings>` thuộc `venues`, theo thứ tự trong dump.

    Dump có dòng dạng `</inproceedings><inproceedings key=…>`: thẻ đóng và thẻ mở kế tiếp chung một dòng.
    """
    wanted = set(venues)
    out: list[tuple[str, str]] = []
    venue: str | None = None
    record: list[str] = []
    for line in lines:
        rest = line
        while rest:
            if venue is None:
                m = next((m for m in START.finditer(rest) if m.group(1) in wanted), None)
                if m is None:
                    break
                venue, record, rest = m.group(1), [], rest[m.start() :]
            head, closed, rest = rest.partition(END)
            record.append(head)
            if not closed:
                break
            m = TITLE.search(" ".join(record))
            title = clean_title(m.group(1)) if m else ""
            if title:
                out.append((venue, title))
            venue = None
    return out


def dedupe(pairs: list[tuple[str, str]]) -> tuple[list[str], Counter]:
    """Tiêu đề duy nhất (giữ lần đầu, xếp theo chữ cái) và số tiêu đề giữ lại theo venue."""
    seen: dict[str, tuple[str, str]] = {}
    for venue, title in pairs:
        seen.setdefault(norm_title(title), (venue, title))
    kept = sorted(seen.values(), key=lambda vt: vt[1])
    return [t for _, t in kept], Counter(v for v, _ in kept)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dapt_titles(corpus: Path, own: list[str]) -> tuple[list[str], dict]:
    """Tiêu đề cho MLM của DAPT: corpus (bỏ dòng trùng tiêu đề train + test) rồi toàn bộ `own`.

    Không cần torch, để `build_ft_title_oof.py --tapt-corpus` và test dùng chung. Trả kèm thông tin ghi
    vào params của cache: sha256 của file corpus, số dòng corpus giữ lại và bỏ vì trùng.
    """
    own_norm = {norm_title(t) for t in own}
    lines = [t for t in corpus.read_text(encoding="utf-8").splitlines() if t.strip()]
    kept = [t for t in lines if norm_title(t) not in own_norm]
    info = {
        "sha256": sha256(corpus),
        "n_corpus": len(kept),
        "n_dropped_own": len(lines) - len(kept),
    }
    return kept + list(own), info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dump", type=Path, help="dblp.xml.gz (hoặc dblp.xml)")
    ap.add_argument("out", type=Path, help="corpus.txt; corpus.json ghi cạnh")
    args = ap.parse_args(argv)
    opener = gzip.open if args.dump.suffix == ".gz" else open
    with opener(args.dump, "rt", encoding="utf-8", errors="replace") as f:
        pairs = venue_titles(f)
    titles, by_venue = dedupe(pairs)
    args.out.write_text("".join(t + "\n" for t in titles), encoding="utf-8")
    info = {
        "venues": list(VENUES),
        "dump": args.dump.name,
        "dump_sha256": sha256(args.dump),
        "n_records": len(pairs),
        "n_titles": len(titles),
        "by_venue": {v: by_venue.get(v, 0) for v in VENUES},
        "corpus_sha256": sha256(args.out),
    }
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"{len(pairs)} records → {len(titles)} unique titles → {args.out}")
    print(json.dumps(info["by_venue"]))


if __name__ == "__main__":
    main()
