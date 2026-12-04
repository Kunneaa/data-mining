"""The DAPT corpus keeps only conference papers of the fixed venues, one cleaned title each, no duplicates."""

import gzip
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

PUT = Path(__file__).resolve().parents[2] / "scripts" / "fetch_dblp_titles.py"

DUMP = """<?xml version="1.0" encoding="ISO-8859-1"?>
<!DOCTYPE dblp SYSTEM "dblp.dtd">
<dblp>
<inproceedings mdate="2020-01-01" key="conf/kr/A20">
<author>A</author>
<title>Answer Set Programming with <i>Weak</i> Constraints.</title>
<booktitle>KR</booktitle>
</inproceedings>
<inproceedings mdate="2020-01-01" key="conf/cav/B21"><author>B</author><title>G&ouml;del Meets
Model Checking.</title></inproceedings>
<inproceedings mdate="2020-01-01" key="conf/lics/C22">
<title>answer set programming with weak constraints</title>
</inproceedings>
<article mdate="2020-01-01" key="journals/tocl/D20">
<title>A Journal Paper.</title>
</article>
<inproceedings mdate="2020-01-01" key="conf/nips/E20">
<title>Off-list Venue.</title>
</inproceedings>
<proceedings mdate="2020-01-01" key="conf/kr/2020">
<title>Proceedings of KR 2020.</title>
</proceedings>
<inproceedings mdate="2020-01-01" key="conf/fmcad/F23">
<author>F</author>
</inproceedings>
<inproceedings mdate="2020-01-01" key="conf/tacas/G24">
<title>Bounded Model Checking</title>
</inproceedings><inproceedings mdate="2020-01-01" key="conf/tacas/H25">
<title>Symbolic Execution.</title>
</inproceedings><inproceedings mdate="2020-01-01" key="conf/icml/I25">
<title>Off-list Again.</title>
</inproceedings><inproceedings mdate="2020-01-01" key="conf/concur/J25">
<title>Bisimulation Games.</title>
</inproceedings>
</dblp>
"""


def test_corpus_keeps_listed_conference_titles_once(tmp_path):
    dump = tmp_path / "dblp.xml.gz"
    with gzip.open(dump, "wt", encoding="utf-8") as f:
        f.write(DUMP)
    out = tmp_path / "corpus.txt"
    run = subprocess.run(
        [sys.executable, str(PUT), str(dump), str(out)], capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stderr
    assert out.read_text(encoding="utf-8").splitlines() == [
        "Answer Set Programming with Weak Constraints",
        "Bisimulation Games",
        "Bounded Model Checking",
        "Gödel Meets Model Checking",
        "Symbolic Execution",
    ]
    info = json.loads(out.with_suffix(".json").read_text())
    assert info["n_records"] == 6 and info["n_titles"] == 5
    assert info["by_venue"]["kr"] == 1 and info["by_venue"]["lics"] == 0
    assert info["by_venue"]["cav"] == 1 and info["by_venue"]["tacas"] == 2
    assert len(info["corpus_sha256"]) == 64


def test_plain_xml_dump_is_read_too(tmp_path):
    dump = tmp_path / "dblp.xml"
    dump.write_text(DUMP, encoding="utf-8")
    out = tmp_path / "corpus.txt"
    run = subprocess.run(
        [sys.executable, str(PUT), str(dump), str(out)], capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stderr
    assert len(out.read_text(encoding="utf-8").splitlines()) == 5


def test_dapt_titles_drop_corpus_lines_that_repeat_own_titles(tmp_path):
    spec = importlib.util.spec_from_file_location("fetch_dblp_titles", PUT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Bounded Model Checking\n\nGödel Meets Model Checking\n", encoding="utf-8")
    own = ["bounded model-checking", "A New Title"]
    titles, info = module.dapt_titles(corpus, own)
    assert titles == ["Gödel Meets Model Checking", "bounded model-checking", "A New Title"]
    assert info["n_corpus"] == 1 and info["n_dropped_own"] == 1
    assert info["sha256"] == module.sha256(corpus)
