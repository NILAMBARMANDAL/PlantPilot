# PlantPilot: Multimodal Agentic RAG for Process-Safety Documents

A retrieval-augmented agent for answering questions over process-safety
documents (safety data sheets, equipment manuals, incident procedures) that
contain not just prose but tables and figures. It ingests PDFs, extracts and
classifies layout (text / table / figure), captions tables and figures,
indexes everything with hybrid lexical+dense retrieval, reranks, answers
through a LangGraph agent with a citation verifier that refuses ungrounded
answers, and can route simple arithmetic questions to real calculation tools
instead of the LLM.

Every piece **runs completely offline, with zero API keys**, using honest
heuristic fallbacks wherever a heavier model would normally go - and every
one of those fallbacks can be swapped for the real thing (a trained YOLO
layout model, real OCR, real embeddings/reranking, a real local or hosted
LLM) by installing `requirements-optional.txt` and/or setting a few env vars.
See "What's complete vs. what needs more" at the bottom.

## Why this design

Real process-safety documents are full of *structured* information - exposure
limit tables, relief-valve sizing tables, incident-tier tables, and
diagrams - that plain text-chunking RAG throws away or mangles. PlantPilot
treats layout classification as a first-class ingestion step, captions
tables/figures explicitly (so they're searchable by what they *mean*, not
just nearby prose), and adds a verifier specifically because getting a
safety threshold wrong because an LLM confabulated it is a much worse
failure mode here than in a general-purpose chatbot.

## Architecture

```
src/plantpilot/
  config.py                   settings (env vars / .env), all with safe defaults
  ingestion/
    sample_docs.py             generates the demo PDF corpus (reportlab)
    pdf_loader.py               classifies each page into text/table/figure
                                blocks (PyMuPDF native table-finder + vector-
                                drawing clustering - see layout_backend below)
    ocr.py                      direct text extraction (born-digital PDFs) or
                                real Tesseract OCR (scanned PDFs)
    vlm_caption.py                captions tables/figures: heuristic (free) or
                                a real VLM call (Ollama llava / Gemini vision)
    chunking.py                  turns classified blocks into retrieval Chunks
  retrieval/
    index.py                     BM25 + dense (sentence-transformers, or a
                                TF-IDF/SVD fallback) hybrid index
    hybrid.py                     Reciprocal Rank Fusion of the two rankings
    reranker.py                    cross-encoder rerank, or lexical-overlap
                                fallback
  agent/
    graph.py                      the LangGraph agent itself (see below)
    llm_backends.py                 extractive heuristic / Ollama / Gemini
                                answer generation
    verifier.py                     citation/grounding check; refuses
                                ungrounded answers rather than passing them
    calc_tools.py                    exposure-margin, unit-conversion, and
                                relief-valve-overpressure calculators
  eval/
    eval_set.py, metrics.py, run_eval.py   the hand-labelled evaluation harness
scripts/
  ingest.py                        generate sample docs (if needed) -> chunk
                                -> build + save the hybrid index
  ask.py                            ask the agent one question from the CLI
  compare_llms.py                    Ollama vs. Gemini: accuracy/latency/cost
data/
  sample_docs/                     the generated demo PDF corpus
  eval/qa_eval.json                 14 hand-labelled questions (12 answerable
                                across all 3 docs + both calc tools, 2
                                deliberately out-of-scope to test refusal)
  index/                            built by scripts/ingest.py (gitignored)
tests/                              unit + end-to-end tests (pytest)
```

### The agent graph

```
                    ┌──────────┐
   question ──────► │  router  │
                    └────┬─────┘
            arithmetic?  │   not arithmetic?
         ┌────────────────┘   └───────────────┐
         ▼                                    ▼
  ┌──────────────┐                     ┌─────────────┐
  │  calc_tools   │                     │  retrieve   │  hybrid BM25 + dense
  └──────┬───────┘                     └──────┬──────┘
         │                                    ▼
         │                             ┌─────────────┐
         │                             │   rerank    │  cross-encoder / lexical
         │                             └──────┬──────┘
         │                                    ▼
         │                             ┌─────────────┐
         │                             │  generate   │  heuristic / Ollama / Gemini
         │                             └──────┬──────┘
         │                                    ▼
         │                             ┌─────────────┐
         │                             │   verify    │  refuses if ungrounded
         │                             └──────┬──────┘
         ▼                                    ▼
        END                                  END
```

The router is a simple keyword + numeric-pattern check (not an LLM call) -
see "What's complete vs. what needs more" for why, and what a production
version would do instead.

## Technologies

PyMuPDF (ingestion/layout/table-finding), ReportLab (synthetic sample PDFs),
rank-bm25 + scikit-learn (hybrid retrieval core), LangGraph + LangChain-core
(agent orchestration), optionally sentence-transformers (dense embeddings +
cross-encoder reranking), optionally Ollama / Google Gemini (LLM + VLM
backends), pytest.

## Setup

Requires **Python 3.11 or 3.12**.

```bash
cd PlantPilot
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
# optional, for the real (non-fallback) components - see requirements-optional.txt:
# pip install -r requirements-optional.txt

cp .env.example .env            # then edit to enable ollama/gemini backends if desired
```

## Running it

```bash
# 1. Generate the sample PDF corpus (if not already present) and build the
#    hybrid index:
python scripts/ingest.py

# 2. Ask it something:
python scripts/ask.py "What is the IDLH threshold for ammonia exposure?"
python scripts/ask.py "We are reading 210 ppm, what is the margin to the 300 ppm IDLH threshold?"
python scripts/ask.py "What is the recommended recipe for chocolate chip cookies?"   # should refuse

# 3. Run the evaluation harness (recall@k pre/post rerank, keyword recall,
#    refusal correctness, routing correctness) over the 14-question
#    hand-labelled eval set:
python -m src.plantpilot.eval.run_eval

# 4. Compare the Ollama vs. Gemini backends on accuracy/latency/cost (skips
#    gracefully if a backend isn't configured - see below):
python scripts/compare_llms.py

# Run the unit/integration tests:
pytest -q
```

## Results (from a run with the default heuristic/offline backends)

See `data/eval/eval_report.json` for the exact, current numbers; from the
run in this repo:

- **Retrieval recall@5: 1.000** (pre- and post-rerank) across all 12
  answerable questions - the reranker never needed to recover from a bad
  initial retrieval on this small corpus, though it still matters as the
  corpus grows.
- **Mean keyword recall: 0.917** - the generated answers contained the
  expected key facts for all but one question (a table-only fact that the
  zero-dependency extractive heuristic backend, which works sentence-by-
  sentence, doesn't surface as well from tabular rows as a real LLM would -
  see below).
- **Refusal accuracy: 1.000** - both deliberately out-of-scope questions
  were correctly refused, and no answerable question was incorrectly
  refused.
- **Routing accuracy: 1.000** - all calculation-style questions were routed
  to the calc tools, all document questions to retrieval.

## What's complete vs. what you'd need for production use

**Complete and fully working, no external services or API keys needed:**
- PDF ingestion with real table detection (PyMuPDF's native table-finder)
  and figure detection (vector-drawing clustering), the chunking pipeline,
  hybrid BM25+dense retrieval with Reciprocal Rank Fusion, the full LangGraph
  agent (routing, retrieval, reranking, generation, verification), the
  citation verifier (refuses ungrounded answers), the calculation tools, and
  the evaluation harness - all runnable end-to-end on the generated sample
  corpus with the heuristic backends, which is the configuration tested
  above.

**To get the "real" version of each pluggable piece**, install
`requirements-optional.txt` and set the corresponding backend in `.env`:
- `PLANTPILOT_VLM_BACKEND=ollama` or `gemini` - real vision-language
  captioning of tables/figures instead of the heuristic (embedded-text-based)
  captioner.
- `PLANTPILOT_LLM_BACKEND=ollama` or `gemini` - real LLM answer generation
  instead of the extractive heuristic. **This is the main thing that would
  improve the keyword-recall score above** - a real LLM can synthesize an
  answer from a table's rows in a way the sentence-extractive heuristic
  can't.
- `PLANTPILOT_OCR_BACKEND=tesseract` - for genuinely scanned PDFs (the
  sample corpus is born-digital, so this isn't needed for the demo, but real
  SDS archives often include scanned legacy documents).
- `PLANTPILOT_LAYOUT_BACKEND=yolo` - a YOLO-based visual layout detector
  (via ultralytics) as an alternative to PyMuPDF's structural approach -
  useful when a document has no text layer at all. Ships with a generic
  COCO-pretrained checkpoint; a real deployment would fine-tune on a
  document-layout dataset (e.g. DocLayNet) for proper table/figure/text
  region accuracy.

**To compare Ollama vs. Gemini** (`scripts/compare_llms.py`): run
`ollama serve` with a model pulled (`ollama pull llama3.1`) for the local
side, and set `GEMINI_API_KEY` for the hosted side. The script measures
latency and keyword-recall for each over the eval set, and estimates
Gemini's per-token cost (Ollama is free/local by definition). It skips
whichever backend isn't configured rather than failing.

**Known, documented simplifications** (not bugs - design choices made to
keep the system honest about what it does without an LLM in the loop):
- The router is keyword/regex-based, not an LLM function-call. A production
  agent would let the LLM decide to call a calc tool and parse its own
  arguments (proper tool-calling), which handles phrasing this router
  doesn't. The current router is transparent about exactly what triggers it
  (see `agent/graph.py::route_node`).
- Figure/table clustering distance thresholds are a simple fixed heuristic
  tuned on the 3 sample documents; a larger/messier real corpus would likely
  need per-template tuning or the YOLO backend.
