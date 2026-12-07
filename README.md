# ClaimLens

**A test harness for RAG over insurance documents: it measures whether the system retrieves the right clause, and fails the build if a change makes it worse.**

RAG demos usually get judged by reading a few answers. ClaimLens measures instead. It runs 62 insurance questions through the retrieval pipeline, checks the retrieved text against the **exact evidence sentences** each answer depends on, and compares every combination of chunking, retrieval and re-ranking. The chosen pipeline is then locked in by a regression gate in CI.

```mermaid
flowchart LR
    Q[62 questions<br/>+ evidence spans] --> P
    subgraph P[pipeline under test]
      direction LR
      C[chunk<br/>fixed · recursive · semantic] --> E[embed<br/>+ heading context] --> V[(ChromaDB)]
      V --> R[retrieve<br/>dense · hybrid] --> RR[re-rank<br/>none · lexical · Claude] --> A[answer]
    end
    P --> M[metrics<br/>recall · precision · MRR · F1 · faithfulness]
    M --> G{gate vs baseline}
    G -- "drop > 3 points" --> X[fail CI]
```

## What it measures

| Metric | Meaning |
| --- | --- |
| **Context recall** | Share of the evidence text found in the retrieved chunks (partial credit when a chunk boundary cuts a sentence) |
| **Context precision** | Rank-aware precision of relevant chunks (RAGAS definition) |
| **MRR / hit rate** | How high the first relevant chunk is ranked |
| **Answer F1** | Token overlap with the reference answer |
| **Faithfulness** | Share of the answer supported by the retrieved context. Offline proxy by default; `--judge claude` uses Claude to split the answer into claims and check each one (the RAGAS method) |

Questions are tagged automatically as **direct** (they reuse the policy's wording) or **paraphrased** (e.g. *"cash stolen"* vs *"money, bank notes"*, *"drive to the office"* vs *"commute"*), based on word overlap with the paragraph holding the evidence. Most failures turn out to be paraphrased questions.

## Results

24 configurations: 3 chunkers × heading context on/off × dense/hybrid × re-rank on/off, with offline LSA embeddings. Best configuration per chunker shown here; full tables are in [`eval/results/`](eval/results).

| Chunking | Recall @4 | Direct | Paraphrased | MRR | Recall @2 |
| --- | --- | --- | --- | --- | --- |
| **Fixed 600 chars** + headers, hybrid, re-rank | **0.924** | 0.987 | **0.856** | **0.847** | **0.891** |
| Recursive (heading → paragraph → sentence) | 0.909 | **1.000** | 0.811 | 0.831 | 0.852 |
| Semantic (embedding breakpoints) | 0.909 | **1.000** | 0.811 | 0.832 | 0.836 |

**What the numbers say**

1. **Chunking is not the bottleneck.** Across all 24 configurations recall ranges only from 0.895 to 0.924 at k=4.
2. **Paraphrased questions are.** Direct questions reach 99–100% recall in every configuration; paraphrased ones top out at 86%. The gains left are in the embedder and query rewriting, not in chunking.
3. **Structure-aware chunkers never cut evidence in half.** Fixed windows miss one direct question because its sentence straddles two chunks, but their larger chunks help on paraphrased questions.
4. **Hybrid retrieval and re-ranking help most when the budget is tight.** At k=2 the best configuration beats the worst by 5.6 points.

The CI workflow also re-runs the comparison with a neural embedder (MiniLM, via Chroma's ONNX runtime) and posts the table to the job summary.

## Quality gate

`pipeline.json` holds the production configuration and `eval/baseline.json` its recorded metrics. On every push:

```text
$ python -m claimlens gate
  context_recall     baseline 0.924   now 0.924
  context_precision  baseline 0.847   now 0.847
  mrr                baseline 0.847   now 0.847
  answer_f1          baseline 0.418   now 0.418
  faithfulness       baseline 1.000   now 1.000

quality gate passed
```

If any metric drops by more than 3 points the command exits with code 1 and the build fails. `tests/test_quality_gate.py` proves the gate trips by running a deliberately weaker pipeline.

## Quick start

```bash
git clone https://github.com/tharanikkumar/claimlens && cd claimlens
pip install -r requirements.txt

pytest -q                                              # 23 tests, no API key needed
python -m claimlens compare                            # 24-config comparison
python -m claimlens ask "Is mould damage covered?"     # production pipeline
python -m claimlens gate                               # regression check

# optional
python -m claimlens compare --embedder minilm          # neural embeddings (downloads ~80 MB)
export ANTHROPIC_API_KEY=...
python -m claimlens compare --judge claude             # LLM-as-judge faithfulness + correctness
```

After an intentional improvement, run `python -m claimlens baseline` to record the new bar.

## Data

| | |
| --- | --- |
| `data/corpus/` | Homeowners policy wording, auto claims handbook, commercial property & business income guide, workers' comp manual |
| `data/qa/insurance_qa.jsonl` | 62 questions, each with a reference answer and verbatim evidence spans (checked to exist in the corpus) |

## Project layout

```
claimlens/
  chunkers.py    fixed, recursive and semantic chunking with character offsets
  retrieval.py   LSA / MiniLM embedders, ChromaDB index, hybrid BM25 fusion, lexical and Claude re-rankers
  pipeline.py    configurable RAG pipeline, extractive and Claude answerers
  metrics.py     evidence-based retrieval metrics, answer F1, faithfulness proxy
  judge.py       Claude LLM-as-judge (claim-level faithfulness, correctness)
  evaluate.py    grid runs and reports
  __main__.py    CLI: compare · gate · baseline · ask
```

## Limitations

- The default answerer is extractive, so answer F1 is a floor. Set `ClaudeGenerator` for generated answers.
- 62 questions are enough to catch regressions, not to separate configurations within about 1 point of each other.
