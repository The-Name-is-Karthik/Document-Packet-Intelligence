from __future__ import annotations

from src.stage1.doc_classifier import apply_slm_type
from src.stage1.pass2_slm import (
    Pass2SeamClassifier,
    apply_split_vote,
    in_pass2_band,
    is_weak_ocr,
    parse_split_json,
    parse_type_json,
    seam_windows,
)
from src.stage1.pipeline import Stage1Pipeline


def test_seam_windows_token_budget():
    prev = " ".join(f"a{i}" for i in range(250))
    curr = " ".join(f"b{i}" for i in range(250))
    tail, head = seam_windows(prev, curr, n_tokens=200)
    assert len(tail.split()) == 200
    assert len(head.split()) == 200
    assert tail.split()[0] == "a50"
    assert head.split()[-1] == "b199"


def test_parse_split_json():
    assert parse_split_json('{"split": true}')[0] is True
    assert parse_split_json('{"split": true, "p": 0.8}')[0] is True
    assert parse_split_json("noise {\"split\": false} extra")[0] is False
    assert parse_split_json("not json") is None


def test_parse_type_json():
    labels = ["Invoice", "Letter / Correspondence", "Other"]
    assert parse_type_json('{"type": "Letter / Correspondence"}', labels) == "Letter / Correspondence"
    assert parse_type_json('{"type": "invoice"}', labels) == "Invoice"
    assert parse_type_json("nope", labels) is None


def test_vote_not_blend():
    assert apply_split_vote(0.50, True) == 0.72
    assert apply_split_vote(0.50, False) == 0.50
    assert apply_split_vote(0.30, True) == 0.30
    assert in_pass2_band(0.50)
    assert not in_pass2_band(0.20)
    assert is_weak_ocr(".... ..")
    assert not is_weak_ocr("Verslag veiligheidsschouw Gembo terrein Locatie 1")


def test_apply_slm_type_only_other():
    assert apply_slm_type("Invoice", 0.8, "Report") == ("Invoice", 0.8)
    lab, conf = apply_slm_type("Other", 0.35, "Report")
    assert lab == "Report"
    assert conf >= 0.55


class _Ext:
    def precompute(self, pages):
        return None


class _Clf:
    extractor = _Ext()

    def __init__(self, p=0.50):
        self.p = p

    def predict_proba(self, prev, curr):
        return self.p

    def route(self, p):
        if p >= 0.85:
            return "confirmed_split"
        if p <= 0.15:
            return "confirmed_continue"
        return "borderline"


_TEXT_A = "INVOICE #8821 Amount due EUR 1200 VAT 21 percent paid"
_TEXT_B = "Curriculum Vitae Jane Doe Education MSc Computer Science"


def test_pass2_vote_raises_split():
    slm = Pass2SeamClassifier(generate_fn=lambda _p: '{"split": true}')
    pages = [
        {"stream_id": "s", "position": 1, "text": _TEXT_A},
        {"stream_id": "s", "position": 2, "text": _TEXT_B},
    ]
    out = Stage1Pipeline(classifier=_Clf(0.50), pass2=True, pass2_clf=slm).process_stream(pages)
    assert out["n_pass2"] == 1
    assert abs(out["probs"][1] - 0.72) < 1e-6
    assert out["boundaries"][0] == 1


def test_pass2_vote_continue_leaves_hgb():
    slm = Pass2SeamClassifier(generate_fn=lambda _p: '{"split": false}')
    pages = [
        {"stream_id": "s", "position": 1, "text": _TEXT_A},
        {"stream_id": "s", "position": 2, "text": _TEXT_A + " page two continuation"},
    ]
    out = Stage1Pipeline(classifier=_Clf(0.50), pass2=True, pass2_clf=slm).process_stream(pages)
    assert out["n_pass2"] == 1
    assert abs(out["probs"][1] - 0.50) < 1e-6


def test_pass2_skips_outside_band():
    called = {"n": 0}

    def gen(_p):
        called["n"] += 1
        return '{"split": true}'

    slm = Pass2SeamClassifier(generate_fn=gen)
    pages = [
        {"stream_id": "s", "position": 1, "text": _TEXT_A},
        {"stream_id": "s", "position": 2, "text": _TEXT_B},
    ]
    out = Stage1Pipeline(classifier=_Clf(0.20), pass2=True, pass2_clf=slm).process_stream(pages)
    assert out["n_pass2"] == 0
    assert called["n"] == 0
    assert abs(out["probs"][1] - 0.20) < 1e-6


def test_pass2_skips_weak_ocr():
    called = {"n": 0}

    def gen(_p):
        called["n"] += 1
        return '{"split": true}'

    slm = Pass2SeamClassifier(generate_fn=gen)
    pages = [
        {"stream_id": "s", "position": 1, "text": ".... .. --"},
        {"stream_id": "s", "position": 2, "text": _TEXT_B},
    ]
    out = Stage1Pipeline(classifier=_Clf(0.50), pass2=True, pass2_clf=slm).process_stream(pages)
    assert out["n_pass2"] == 0
    assert called["n"] == 0


def test_predict_type_mock():
    slm = Pass2SeamClassifier(generate_fn=lambda _p: '{"type": "Report"}')
    labels = ["Invoice", "Report", "Other"]
    assert slm.predict_type({"text": _TEXT_A}, labels) == "Report"
