# Meeting AI Analyzer (Share Edition)

A Gradio web app that transcribes meeting audio with **Whisper large-v3** and
analyzes it with an NLP pipeline (T5 summary, RoBERTa + spaCy entities,
decisions, action items, deadlines). Includes the **fine-tuned T5 summarizer**,
so summaries behave exactly like the original project.

## What's in this folder

- ✅ The complete application code (`app.py`, `pipeline.py`, `offline_env.py`, `hybrid_snippets/`)
- ✅ The fine-tuned T5 summarizer (`t5_meetingbank_finetuned/`)
- ❌ The big model weights (`models_cache/`) — **downloads automatically in Step 1**

## Step 1 — Setup (run once, needs internet)

```bash
python setup.py
```

or double-click `setup.bat` on Windows.

This installs all Python libraries, the spaCy English model, and downloads the
4 app models (~4.6 GB) into `./models_cache`:

| Model | Purpose |
|---|---|
| `openai/whisper-large-v3` | audio transcription (ASR) |
| `t5-small` | summarizer fallback |
| `Jean-Baptiste/roberta-large-ner-english` | people / org / location extraction |
| `sentence-transformers/all-MiniLM-L6-v2` | semantic deduplication of action items |

## Step 2 — Run (works fully offline afterwards)

```bash
python app.py
```

or double-click `run.bat` on Windows. Then open <http://127.0.0.1:7860>.

## Usage

1. **Upload audio** (.wav / .mp3 / .m4a) → click **Transcribe Audio**, or
   **paste a transcript** → click **Analyze Meeting**.
2. The app shows: summary, people, decisions, proposals, action items,
   deadlines, full JSON, and a **Download JSON Result** button.

## Notes

- The first transcription may take a moment while Whisper loads (~3 GB); the
  first analysis loads the other models once. Afterwards everything is cached.
- The app runs **fully offline** after Step 1 — no internet is needed while using it.
- GPU is optional: the app uses the GPU if available, otherwise CPU.

## Project layout

```
share/
├── setup.py                  # Step 1: installs libraries + downloads models
├── app.py                    # Step 2: the Gradio web app
├── pipeline.py               # model loading + inference wrappers (offline)
├── offline_env.py            # offline env flags (set before importing gradio)
├── requirements.txt          # Python dependencies
├── hybrid_snippets/          # hybrid extraction pipeline (regex + spaCy + MiniLM)
├── t5_meetingbank_finetuned/ # fine-tuned T5 summarizer (ships with the app)
├── setup.bat                 # Windows double-click shortcut for setup.py
├── run.bat                   # Windows double-click shortcut for app.py
└── models_cache/             # created by setup.py (all downloaded models)
```
