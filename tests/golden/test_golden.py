import hashlib
import subprocess
import sys
from pathlib import Path


def test_only_final_submissions_and_configs_are_present() -> None:
    golden = Path(__file__).resolve().parent
    root = golden.parents[1]
    final = {
        "avg5s": ("e5-avg5s.env", "2026-12-14-avg5s-s42.csv"),
        "science": ("e5-avg5s-science.env", "2026-12-14-avg5s-science-s42.csv"),
        "blend": ("blend-avg3-pkgv2.env", "2026-12-13-blend-avg3-pkgv2-s42.csv"),
    }
    submissions = root / "reports" / "submissions"
    configs = root / "configs"
    assert {p.name for p in configs.glob("*.env")} == {cfg for cfg, _ in final.values()}
    assert {p.name for p in submissions.glob("*.csv")} == {csv for _, csv in final.values()}
    for name, (_, csv) in final.items():
        reference = (golden / f"golden.ref.{name}.txt").read_text().splitlines()
        expected = next(line.split()[1] for line in reference if line.startswith("submission "))
        assert hashlib.sha256((submissions / csv).read_bytes()).hexdigest() == expected


def test_golden_ignores_dotenv_and_inherited_project_settings(tmp_path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".env").write_text("PAPER_PRIORITY_FT_BLOCK=dotenv\n")
    frozen = repo / "reports" / "submissions"
    frozen.mkdir(parents=True)
    (frozen / "reference.csv").write_text("old output")
    cfg = repo / "named.env"
    cfg.write_text("# config\nPAPER_PRIORITY_FT_BLOCK=named\nOMP_NUM_THREADS=2\n")
    app = repo / "src" / "paper_priority" / "app"
    app.mkdir(parents=True)
    for package in (app.parent, app):
        (package / "__init__.py").touch()
    (app / "main.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "assert not Path('.env').exists()\n"
        "assert not Path('reports/submissions').exists()\n"
        "assert os.environ['OMP_NUM_THREADS'] == '2'\n"
        "assert 'OPENBLAS_NUM_THREADS' not in os.environ\n"
        "assert 'PAPER_PRIORITY_ARTIFACTS_DIR' not in os.environ\n"
        "Path('artifacts').mkdir()\n"
        "Path('artifacts/submission.csv').write_text(os.environ['PAPER_PRIORITY_FT_BLOCK'])\n"
    )
    monkeypatch.setenv("PAPER_PRIORITY_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setenv("PAPER_PRIORITY_FT_BLOCK", "inherited")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "7")
    saved = tmp_path / "saved.csv"
    golden = Path(__file__).with_name("golden.py")

    run = subprocess.run(
        [
            sys.executable,
            "-I",
            str(golden),
            str(repo),
            "--config",
            str(cfg),
            "--save-submission",
            str(saved),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    expected = hashlib.sha256(b"named").hexdigest()
    assert f"{'submission':20s} {expected}" in run.stdout
    assert not (repo / "artifacts").exists()
    assert saved.read_bytes() == b"named"
