import json
import shutil
import subprocess
import sys

import pytest

from docqa.cli import main
from tests.conftest import ROOT, SAMPLES


@pytest.fixture(scope="module")
def built_index(tmp_path_factory):
    out = tmp_path_factory.mktemp("cli") / "index.json"
    assert main(["index", str(SAMPLES), "--out", str(out)]) == 0
    return out


def test_cli_index_reports_counts(tmp_path, capsys):
    out = tmp_path / "i.json"
    assert main(["index", str(SAMPLES), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Indexed 3 file(s), 11 page(s)" in text and out.is_file()


def test_cli_ask_prints_answer_and_sources(built_index, capsys):
    assert main(["ask", "How long is the HEPA filter replacement interval?", "--index", str(built_index)]) == 0
    out = capsys.readouterr().out
    assert "6 months" in out and "airpure_manual.pdf p.3" in out and "Sources:" in out and "similarity" in out


def test_cli_ask_out_of_scope_says_not_found(built_index, capsys):
    main(["ask", "What is the capital of Cameroon?", "--index", str(built_index)])
    assert "Not found in the documents" in capsys.readouterr().out


def test_cli_ask_json(built_index, capsys):
    main(["ask", "Can gift cards be refunded?", "--index", str(built_index), "--json"])
    d = json.loads(capsys.readouterr().out)
    assert d["abstained"] is False and d["sources"][0]["file"] == "shipping_faq.pdf" and d["sources"][0]["page"] == 3


def test_cli_missing_index_exit_code(tmp_path, capsys):
    assert main(["ask", "q", "--index", str(tmp_path / "none.json")]) == 2
    assert "index not found" in capsys.readouterr().err


def test_cli_llm_mode_without_env_refuses(built_index, monkeypatch, capsys):
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    assert main(["ask", "q", "--index", str(built_index), "--generator", "llm"]) == 2
    assert "LLM_BASE_URL" in capsys.readouterr().err


def test_cli_stale_index_warns_and_strict_fails(tmp_path, capsys):
    d = tmp_path / "docs"
    shutil.copytree(SAMPLES, d)
    idx = tmp_path / "i.json"
    main(["index", str(d), "--out", str(idx)])
    (d / "shipping_faq.pdf").write_bytes((d / "leave_policy.pdf").read_bytes())  # change content
    capsys.readouterr()
    assert main(["ask", "Can gift cards be refunded?", "--index", str(idx)]) == 0
    assert "stale" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        main(["ask", "Can gift cards be refunded?", "--index", str(idx), "--strict"])
    assert e.value.code == 3


def test_cli_index_skips_corrupt_and_reports(tmp_path, corrupt_pdf, capsys):
    d = tmp_path / "docs"
    shutil.copytree(SAMPLES, d)
    shutil.copy(corrupt_pdf, d / "corrupt.pdf")
    assert main(["index", str(d), "--out", str(tmp_path / "i.json")]) == 0
    cap = capsys.readouterr()
    assert "skipped: corrupt.pdf" in cap.err and "Indexed 3 file(s)" in cap.out


def test_cli_index_only_bad_pdf_fails_cleanly(tmp_path, corrupt_pdf, capsys):
    assert main(["index", str(corrupt_pdf), "--out", str(tmp_path / "i.json")]) == 2
    assert "nothing to index" in capsys.readouterr().err


def test_cli_chat_loop(built_index, monkeypatch, capsys):
    answers = iter(["How do I activate the child lock?", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert main(["chat", "--index", str(built_index)]) == 0
    out = capsys.readouterr().out
    assert "docqa chat" in out and "3 seconds" in out


def test_python_dash_m_end_to_end(tmp_path):
    """Real subprocess: index + ask exactly like the README quick start."""
    idx = tmp_path / "index.json"
    env_cwd = str(ROOT)
    r = subprocess.run([sys.executable, "-m", "docqa", "index", "samples", "--out", str(idx)],
                       cwd=env_cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([sys.executable, "-m", "docqa", "ask", "How much does standard shipping cost?", "--index", str(idx)],
                       cwd=env_cwd, capture_output=True, text=True)
    assert r.returncode == 0 and "4.90 euros" in r.stdout and "shipping_faq.pdf p.1" in r.stdout


# ------------------------------------------------------------------- Streamlit
def test_streamlit_app(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Indexed 3 file(s)" in m.value for m in at.markdown)
    at.text_input(key="question").set_value("How long is the warranty?").run()
    assert not at.exception
    body = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "airpure_manual.pdf" in body and "not LLM-generated" in body
    at.text_input(key="question").set_value("What is the capital of Cameroon?").run()
    assert any("Not found in the documents" in i.value for i in at.info)


# ------------------------------------------------------------------------ eval
def _load_eval():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_eval", ROOT / "eval" / "run_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_set_shape():
    data = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    assert len(data["in_scope"]) >= 30 and len(data["out_of_scope"]) >= 8
    assert all({"q", "file", "page"} <= set(x) for x in data["in_scope"])


def test_eval_is_reproducible_and_matches_readme():
    mod = _load_eval()
    a, b = mod.run_eval(), mod.run_eval()
    assert a == b
    assert a["hit_at_3"] >= a["hit_at_1"] >= 0.8
    assert a["abstain_accuracy"] == 1.0
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for key in ("hit_at_1", "hit_at_3", "abstain_accuracy", "in_scope_answered"):
        assert f"{a[key]:.1%}" in readme, f"README eval table is out of date for {key}"


def test_eval_script_cli(capsys):
    mod = _load_eval()
    assert mod.main([]) == 0
    assert "hit@1" in capsys.readouterr().out
