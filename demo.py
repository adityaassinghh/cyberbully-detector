"""A small made-up class chat so the dashboard has something to show.

    python -m src.demo
"""
from __future__ import annotations

from . import db
from .config import force_utf8_stdout
from .service import ingest

DEMO_MESSAGES = [
    ("class-9b", "student_01", "hey can someone share the science notes for chapter 5?"),
    ("class-9b", "student_02", "sure, sending them now 🙂"),
    ("class-9b", "student_03", "thanks yaar, tu toh legend nikla 😂"),
    ("class-9b", "student_04", "this maths homework is so dumb, i hate it"),
    ("class-9b", "student_05", "you are such a loser, everyone laughs at you"),
    ("class-9b", "student_05", "nobody likes you, just leave the group"),
    ("class-9b", "student_06", "tu bilkul bewakoof hai, koi tere saath nahi baithega"),
    ("class-9b", "student_07", "someone called me stupid today, what should I do?"),
    ("class-9b", "student_08", "i will beat you up after school"),
    ("class-9b", "student_08", "tujhe school ke baad marunga, bachke rehna"),
    ("class-9b", "student_09", "I'm going to crush this physics test tomorrow"),
    ("class-9b", "student_10", "kal ka homework kya hai?"),
    ("class-9b", "student_11", "arre pagal, thanks for the notes yaar 😂"),
    ("class-9b", "student_12", "L0SER!!! nobody wants you here"),
    ("class-9b", "student_13", "see you after school at the sports ground"),
]


def load_demo(detector, thresholds=None) -> int:
    db.init_db()
    for channel, author, text in DEMO_MESSAGES:
        ingest(detector, channel, author, text, thresholds)
    return len(DEMO_MESSAGES)


def main() -> None:
    force_utf8_stdout()
    from .detector import Detector

    det = Detector()
    n = load_demo(det)
    print(f"Loaded {n} demo messages into {db.DB_PATH}")
    for r in db.get_queue("pending"):
        print(f"  [{r['label']:<9} {r['confidence']:.0%}] {r['text']}")


if __name__ == "__main__":
    main()
