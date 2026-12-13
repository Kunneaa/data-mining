import hashlib
import subprocess
import sys
from pathlib import Path


def test_golden_ignores_dotenv_and_inherited_project_settings(tmp_path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".env").write_text("PAPER_PRIORITY_FT_BLOCK=dotenv\n")
    cfg = repo / "named.env"
    cfg.write_text("# config\nPAPER_PRIORITY_FT_BLOCK=named\n")
    app = repo / "src" / "paper_priority" / "app"
    app.mkdir(parents=True)
    for package in (app.parent, app):
        (package / "__init__.py").touch()
    (app / "main.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "assert not Path('.env').exists()\n"
        "assert 'PAPER_PRIORITY_ARTIFACTS_DIR' not in os.environ\n"
        "Path('artifacts').mkdir()\n"
        "Path('artifacts/submission.csv').write_text(os.environ['PAPER_PRIORITY_FT_BLOCK'])\n"
    )
    monkeypatch.setenv("PAPER_PRIORITY_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setenv("PAPER_PRIORITY_FT_BLOCK", "inherited")
    golden = Path(__file__).with_name("golden.py")

    run = subprocess.run(
        [sys.executable, "-I", str(golden), str(repo), "--config", str(cfg)],
        capture_output=True,
        text=True,
        check=True,
    )

    expected = hashlib.sha256(b"named").hexdigest()
    assert f"{'submission':20s} {expected}" in run.stdout
    assert not (repo / "artifacts").exists()
