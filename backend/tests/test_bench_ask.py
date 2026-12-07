"""vi bench-ask: label CSV, answers judged like Check answers, report per model."""

import csv
import dataclasses
import json

import pytest

import app.nodes  # noqa: F401 - registers built-in nodes
from app import cli
from app.cli_ask import judge, read_ask_labels
from app.core.settings import get_settings
from app.models.catalog import default_catalog
from app.models.vlm import Reply


def test_judge_reads_answers_like_check_answers():
    assert judge("yes_no", "Yes, it is.", "yes", []) == "right"
    assert judge("yes_no", "No.", "yes", []) == "wrong"
    assert judge("yes_no", "Maybe", "yes", []) == "unsure"
    assert judge("number", "There are 3.", "3", []) == "right"
    assert judge("choice", "It is red.", "red", ["red", "blue"]) == "right"
    assert judge("text", " Lid  Closed ", "lid closed", []) == "right"
    with pytest.raises(ValueError):
        judge("yes_no", "yes", "perhaps", [])


def test_empty_expected_rows_are_skipped(tmp_path):
    path = tmp_path / "l.csv"
    path.write_text("video,ts,question,expected\nv,1.0,Closed?,yes\nv,2.0,Closed?,\n",
                    encoding="utf-8")
    assert [(r.ts, r.expected) for r in read_ask_labels(path)] == [(1.0, "yes")]


class Fake:
    model_id = "fake"

    def __init__(self) -> None:
        self.pictures: list[int] = []

    def ask(self, image, question, timeout_s, more=()):
        self.pictures.append(1 + len(more))
        return Reply("yes" if image.mean() > 0 else "no", self.model_id, 0.01)


def test_template_then_run_reports_accuracy(tmp_path, test_video, monkeypatch, capsys):
    fake = Fake()
    entries = {k: dataclasses.replace(v, build=lambda params, f=fake: f)
               for k, v in default_catalog._entries["ask_image"].items()}
    monkeypatch.setitem(default_catalog._entries, "ask_image", entries)
    monkeypatch.setenv("VI_DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    try:
        out = tmp_path / "labels.csv"
        assert cli.main(["bench-ask", "template", "--video", str(test_video), "--question",
                         "Is there a square?", "--every", "0.5", "--limit", "3",
                         "--frames", "2", "--span", "0.2", "--out", str(out)]) == 0
        rows = list(csv.DictReader(out.open(encoding="utf-8")))
        assert len(rows) == 3 and len(list((tmp_path / "labels").glob("*.jpg"))) == 6
        rows[0]["expected"], rows[1]["expected"] = "yes", "no"
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report = tmp_path / "report.json"
        assert cli.main(["bench-ask", "run", "--labels", str(out), "--models", "qwen3-vl-2b",
                         "--frames", "2", "--span", "0.2", "--out", str(report)]) == 0
        result = json.loads(report.read_text(encoding="utf-8"))["models"]["qwen3-vl-2b"]
        assert result["asked"] == 2 and result["right"] + result["wrong"] == 2
        assert fake.pictures == [2, 2]
    finally:
        get_settings.cache_clear()
