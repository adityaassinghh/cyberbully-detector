# Hinglish-Aware Cyberbullying Detector for School Chats

Flags harassment in English + Hinglish (Roman-script Hindi) messages and sends it to a
**moderator dashboard**. The model only flags; a human decides. Nothing is auto-punished.

Classes: `safe`, `offensive`, `bullying`, `threat`.

## Run it in VS Code (5 minutes)

1. **File > Open Folder...** and choose `cyberbully-detector`. Accept the "install recommended extensions" prompt (Python, Debugpy).
2. Open a terminal (**Terminal > New Terminal**) and create the environment:

   Windows (PowerShell)
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope Process Bypass
   pip install -r requirements.txt
   ```
   macOS / Linux
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Press **Ctrl+Shift+P > Python: Select Interpreter** and pick the `.venv` one.
4. Build and train (or use **Run and Debug** configs 1 and 2 in the sidebar):
   ```bash
   python -m src.make_sample_data
   python -m src.train_baseline --fit-all
   ```
5. Start the dashboard (config 5) and click **Load demo conversation** in the sidebar:
   ```bash
   streamlit run dashboard.py
   ```
6. Optional API (config 4), then open http://127.0.0.1:8000/docs :
   ```bash
   uvicorn api:app --reload --port 8000
   ```
7. Tests: `pytest` (or the VS Code Testing panel).

## Project layout

```
src/
  preprocess.py        normalise leetspeak, elongation, Hinglish spellings; mask PII
  make_sample_data.py  SYNTHETIC English+Hinglish dataset (with hard negatives)
  train_baseline.py    TF-IDF char+word n-grams + Logistic Regression
  train_transformer.py fine-tune XLM-R / MuRIL / IndicBERT (needs torch)
  detector.py          inference + occlusion-based word explanations
  labels.py            labels + severity-first threshold rule
  metrics.py           macro F1, per-class, per-language, false-alarm / miss rates
  db.py, service.py    SQLite moderation queue, retention purge, PII masking
api.py                 FastAPI service
dashboard.py           Streamlit moderator UI
tests/                 pytest smoke tests
```

## Read this before you put numbers on a resume

- The bundled data is **synthetic and template-generated**. It exists so everything runs end to end. On held-out templates the baseline scores roughly **0.70-0.75 macro F1** (it varies by split), and it makes visible mistakes, for example flagging "good morning everyone, assembly at 8" as bullying because "everyone" appears in many bullying templates.
- The highlighted "trigger words" show what the model really uses. On synthetic data it learns sentence shapes as much as insult words. Real data fixes this.
- **Do not quote these scores.** Train on real labelled data, then report that.

## Using real data

Any CSV with columns `text,label` (optional `lang` = `en`/`hinglish`) works:

```bash
python -m src.train_baseline --data data/my_dataset.csv --fit-all
python -m src.train_transformer --data data/my_dataset.csv --model xlm-roberta-base --epochs 3
```

Labels must be one of `safe, offensive, bullying, threat`. To map a binary dataset (HASOC / TRAC / Jigsaw) in pandas:

```python
df = pd.read_csv("hasoc.csv")
df["label"] = df["task_1"].map({"NOT": "safe", "HOF": "offensive"})
df[["text", "label"]].to_csv("data/my_dataset.csv", index=False, encoding="utf-8")
```

Check each dataset's licence and terms. Use public data or invented examples, never real students' chats.

## Transformer model (optional)

```bash
pip install -r requirements-transformer.txt     # install PyTorch for your machine first
python -m src.train_transformer --epochs 3
```

CPU training is slow; a free Colab/Kaggle GPU is the practical route (copy `models/transformer/` back afterwards). Once `models/transformer/` exists the API and dashboard use it automatically. Set `CB_BACKEND=baseline` to force the baseline. This script was not executed during development here, so expect to fix small version issues on first run.

## How it decides

- `threat` is flagged at probability >= 0.35, `bullying` >= 0.45, `offensive` >= 0.50 (see `src/labels.py`). Missing a real threat is worse than reviewing a false alarm, so a flag can fire even when "safe" is the top class. Adjust live with the dashboard sliders.
- Hard negatives are in the training data: friendly teasing, "I'll crush this test", and quoted abuse ("someone called me stupid, what do I do?").

## Responsible-AI features (talk about these in interviews)

- Human-in-the-loop review: confirm, correct the label, or dismiss.
- Raw text never stored: links, emails, phone numbers, @mentions masked first. Authors are pseudonymous aliases.
- Retention: `Purge old messages` in the dashboard, or `POST /admin/purge`.
- Optional `CB_API_KEY` env var protects moderator endpoints.
- Feedback loop: export reviewed messages and retrain with `--extra data/feedback.csv`. Limit: only flagged messages reach moderators, so missed bullying is not captured.

## Known limitations

- Sarcasm, in-group slang, and context across several messages are weak spots.
- Spaced-out letters ("s t u p i d") and Devanagari-heavy text are not normalised.
- Possible dialect bias: test performance by language and region before trusting it, and report it.

## Resume bullets (replace brackets with YOUR measured results)

- Built a Hinglish-aware cyberbullying detector for school chats (TF-IDF baseline vs fine-tuned [model]) reaching [X]% macro F1 on [dataset]; audited false alarms and per-language performance.
- Developed a human-in-the-loop moderation dashboard (Streamlit, FastAPI, SQLite) with word-level explanations, PII masking, retention controls and a feedback-to-retraining loop.
