"""Moderator dashboard.   streamlit run dashboard.py

Human-in-the-loop: the model only FLAGS. A moderator confirms, corrects or dismisses.
Reviewed messages can be exported as extra training data.
"""
import re

import pandas as pd
import streamlit as st

from src import db
from src.config import FEEDBACK_CSV
from src.demo import load_demo
from src.detector import Detector
from src.labels import DEFAULT_THRESHOLDS, LABELS
from src.service import ingest

st.set_page_config(page_title="Chat Safety Moderator", page_icon="🛡️", layout="wide")
db.init_db()

COLORS = {"threat": "red", "bullying": "orange", "offensive": "violet", "safe": "green"}
SEVERITY_RANK = {"threat": 0, "bullying": 1, "offensive": 2, "safe": 3}


@st.cache_resource(show_spinner="Loading model...")
def get_detector() -> Detector:
    return Detector()


try:
    detector = get_detector()
except FileNotFoundError:
    st.error("No trained model found. In a terminal run:")
    st.code("python -m src.make_sample_data\npython -m src.train_baseline --fit-all", language="bash")
    st.stop()

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|>~:])")


def md_escape(s: str) -> str:
    """Stop user text from being interpreted as markdown (or :color[...] directives)."""
    return _MD_SPECIAL.sub(r"\\\1", s)


def highlight(text: str, trigger_words: list[str]) -> str:
    trig = {w.lower().strip(".,!?;:'\"") for w in trigger_words}
    out = []
    for tok in text.split():
        core = tok.lower().strip(".,!?;:'\"")
        out.append(f":red[**{md_escape(tok)}**]" if core in trig else md_escape(tok))
    return " ".join(out)


def badge(label: str) -> str:
    return f":{COLORS[label]}[**{label.upper()}**]"


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🛡️ Chat Safety")
    st.caption(f"Model backend: **{detector.backend_name}**")

    st.subheader("Sensitivity")
    st.caption("Lower = flags more (fewer misses, more false alarms). Applies to NEW messages.")
    thresholds = {
        "threat": st.slider("Threat", 0.05, 0.95, DEFAULT_THRESHOLDS["threat"], 0.05),
        "bullying": st.slider("Bullying", 0.05, 0.95, DEFAULT_THRESHOLDS["bullying"], 0.05),
        "offensive": st.slider("Offensive", 0.05, 0.95, DEFAULT_THRESHOLDS["offensive"], 0.05),
    }

    st.divider()
    if st.button("Load demo conversation", use_container_width=True):
        n = load_demo(detector, thresholds)
        st.success(f"Added {n} demo messages")
        st.rerun()

    st.subheader("Data retention")
    days = st.number_input("Delete messages older than (days)", min_value=1, max_value=365, value=30)
    if st.button("Purge old messages", use_container_width=True):
        st.success(f"Deleted {db.purge_older_than(int(days))} messages")
        st.rerun()

    st.divider()
    st.caption(
        "Privacy: links, emails, phone numbers and @mentions are masked before storage. "
        "Use pseudonymous author aliases, never real names."
    )

queue_tab, try_tab, stats_tab = st.tabs(["📥 Moderation queue", "🧪 Try a message", "📊 Stats & feedback"])

# --------------------------------------------------------------- queue tab
with queue_tab:
    pending = sorted(db.get_queue("pending", limit=100), key=lambda m: (SEVERITY_RANK[m["label"]], -m["id"]))
    st.subheader(f"{len(pending)} message(s) waiting for review")
    if not pending:
        st.info("Nothing to review. Use **Load demo conversation** in the sidebar, or post messages via the API.")

    for m in pending:
        with st.container(border=True):
            left, right = st.columns([3, 1])
            with left:
                st.markdown(
                    f"{badge(m['label'])} &nbsp;·&nbsp; model confidence {m['confidence']:.0%} "
                    f"&nbsp;·&nbsp; `{m['author']}` in `#{m['channel']}` &nbsp;·&nbsp; {m['created_at']} UTC"
                )
                st.markdown(highlight(m["text"], [w["word"] for w in m["top_words"]]))
                if m["top_words"]:
                    st.caption("Highlighted = words that pushed the model towards this flag.")
                with st.expander("Conversation context"):
                    context = db.get_context(m["id"])
                    if not context:
                        st.write("No earlier messages in this channel.")
                    for c in context:
                        st.markdown(f"`{c['author']}`: {md_escape(c['text'])}")
            with right:
                final = st.selectbox("Final label", LABELS, index=LABELS.index(m["label"]), key=f"label_{m['id']}")
                confirm_col, dismiss_col = st.columns(2)
                if confirm_col.button("Confirm", key=f"confirm_{m['id']}", type="primary", use_container_width=True):
                    db.review(m["id"], "confirm", final)
                    st.rerun()
                if dismiss_col.button("Dismiss", key=f"dismiss_{m['id']}", use_container_width=True, help="False alarm"):
                    db.review(m["id"], "dismiss")
                    st.rerun()

# ----------------------------------------------------------------- try tab
with try_tab:
    st.subheader("Score a message")
    text = st.text_area("Message", placeholder="Type English or Hinglish...", height=100)
    add_to_queue = st.checkbox("Also add to the moderation queue (masked text is stored)")
    if st.button("Analyze", type="primary") and text.strip():
        if add_to_queue:
            result = ingest(detector, "try-it", "demo_user", text, thresholds)
        else:
            result = detector.predict(text, thresholds=thresholds)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"### {badge(result['label'])}")
            st.write(f"Confidence: **{result['confidence']:.0%}**  |  Flagged for review: **{'yes' if result['flagged'] else 'no'}**")
            st.markdown(highlight(result["text"], [w["word"] for w in result["top_words"]]))
        with c2:
            st.bar_chart(
                pd.DataFrame({"probability": list(result["probs"].values())}, index=list(result["probs"].keys()))
            )

# ----------------------------------------------------------------- stats tab
with stats_tab:
    s = db.stats()
    a, b, c, d = st.columns(4)
    a.metric("Messages scored", s["total"])
    b.metric("Awaiting review", s["pending"])
    c.metric("Reviewed", s["reviewed"])
    d.metric("False-alarm rate", "n/a" if s["false_alarm_rate"] is None else f"{s['false_alarm_rate']:.0%}")
    st.caption("False-alarm rate = share of reviewed flags that moderators dismissed.")

    if s["flagged_by_label"]:
        st.subheader("Flags by type")
        st.bar_chart(pd.Series(s["flagged_by_label"], name="flags"))

    st.subheader("Turn reviews into training data")
    st.write(
        "Export reviewed messages (confirmed or dismissed) to a CSV, then retrain:\n\n"
        "`python -m src.train_baseline --extra data/feedback.csv`"
    )
    if st.button("Export feedback CSV"):
        total_rows = db.export_feedback(FEEDBACK_CSV)
        st.success(f"{FEEDBACK_CSV} now has {total_rows} rows")
    if FEEDBACK_CSV.exists():
        st.download_button("Download feedback.csv", FEEDBACK_CSV.read_bytes(), "feedback.csv", "text/csv")
    st.caption(
        "Limit: only messages the model flagged reach moderators, so this data has no missed bullying. "
        "Add missed examples to the CSV by hand."
    )
