import pytest

from src import db
from src.config import BASELINE_PATH
from src.labels import decide
from src.preprocess import mask_pii, normalize
from src.service import ingest


def test_normalize_leetspeak_and_punctuation():
    assert normalize("L0SER!!!") == "loser !!"


def test_normalize_hinglish_variants():
    assert normalize("Paagal BEWKOOF") == "pagal bewakoof"


def test_normalize_keeps_numbers():
    assert "1000" in normalize("I scored 1000 points")


def test_mask_pii_removes_personal_data():
    masked = mask_pii("@raj mail a@b.com or call 9876543210 http://x.y/z")
    for secret in ("@raj", "a@b.com", "9876543210", "http://"):
        assert secret not in masked
    assert "@user" in masked


def test_decide_prefers_severe_class_over_argmax():
    # safe has the highest probability but threat clears its (low) threshold
    assert decide([0.60, 0.00, 0.02, 0.38])[0] == "threat"
    assert decide([0.90, 0.05, 0.03, 0.02])[0] == "safe"


class FakeDetector:
    backend_name = "fake"

    def predict(self, text, explain=True, thresholds=None):
        flagged = "idiot" in text
        return {
            "text": text,
            "label": "bullying" if flagged else "safe",
            "confidence": 0.9,
            "flagged": flagged,
            "probs": {"safe": 0.1, "offensive": 0.0, "bullying": 0.9, "threat": 0.0},
            "top_words": [{"word": "idiot", "impact": 0.5}] if flagged else [],
            "backend": "fake",
        }


def test_db_review_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db()
    fake = FakeDetector()

    ok = ingest(fake, "c1", "student_1", "hello there @bob")
    bad = ingest(fake, "c1", "student_2", "you idiot, call 9876543210")

    queue = db.get_queue("pending")
    assert [m["id"] for m in queue] == [bad["id"]]
    assert "9876543210" not in queue[0]["text"]  # masked BEFORE storage
    assert [m["text"] for m in db.get_context(bad["id"])] == ["hello there @user"]
    assert db.get_queue("clear")[0]["id"] == ok["id"]

    assert db.review(bad["id"], "dismiss") is True
    assert db.review(bad["id"], "dismiss") is False  # cannot review twice
    stats = db.stats()
    assert stats["reviewed"] == 1 and stats["false_alarm_rate"] == 1.0

    feedback = tmp_path / "feedback.csv"
    assert db.export_feedback(feedback) == 1
    assert "safe" in feedback.read_text(encoding="utf-8")

    assert db.purge_older_than(30) == 0  # both messages are brand new
    with db.get_conn() as conn:  # back-date them to 60 days ago
        conn.execute("UPDATE messages SET created_at = datetime('now', '-60 days')")
    assert db.purge_older_than(30) == 2
    with pytest.raises(ValueError):
        db.purge_older_than(-1)


@pytest.mark.skipif(not BASELINE_PATH.exists(), reason="train the baseline first")
def test_trained_baseline_end_to_end():
    from src.detector import Detector

    det = Detector(backend="baseline")
    assert det.predict("i will beat you up after school")["label"] == "threat"
    assert det.predict("can someone share the notes for chapter 5?")["label"] == "safe"
    result = det.predict("you are such a loser, everyone laughs at you")
    assert result["flagged"] and set(result["probs"]) == {"safe", "offensive", "bullying", "threat"}
