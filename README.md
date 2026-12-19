# Ask the 10-K: RAG over SEC filings, evaluated on FinanceBench

Ask a question about a public company's annual report (10-K), and the system answers from the filing itself, citing the pages it used. Everything runs locally on a laptop CPU with open models, so no API key is needed and no data leaves the machine.

![Results](figures/results.png)

## What it does

1. **Ingest.** Extracts text page by page from 84 real 10-K and 10-Q PDFs (PyMuPDF) and splits it into overlapping 220-word chunks that keep their page number: 42,549 chunks in all.
2. **Expand the query.** The LLM rewrites the question into the vocabulary of the page that holds the answer, for example "Consolidated Statements of Cash Flows" and "Purchases of property, plant and equipment".
3. **Retrieve.** Searches inside the filing the question is about. BM25 keyword search on the expanded query picks 30 candidates; `bge-small-en-v1.5` embeddings re-rank them, and reciprocal rank fusion combines the two rankings.
4. **Answer.** `Qwen2.5-3B-Instruct` (4-bit GGUF, llama.cpp) answers from the top 4 passages only, shows its arithmetic, cites pages as `[p.N]`, and says "Not found in the filing" when the passages don't support an answer.

## Evaluation

**Data:** [FinanceBench](https://github.com/patronus-ai/financebench) (Islam et al., 2023), the open-source set of 150 questions written by financial analysts about real filings, each with an expert answer and the page that supports it.

**Retrieval (all 150 questions):** a hit means a retrieved chunk comes from the expert's evidence page.

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 |
|---|---|---|---|---|
| Keyword (BM25) | 16.0% | 23.3% | 25.3% | 32.0% |
| Keyword + query expansion | 16.0% | 22.7% | 26.7% | 36.7% |
| Hybrid (BM25 + embeddings) | 16.7% | 22.7% | 28.7% | 36.7% |
| **Hybrid + query expansion** | 16.7% | 27.3% | **34.0%** | **45.3%** |

**Answers (60-question sample):** running the model on CPU takes about 53 seconds per question, so answers were generated for a fixed, stratified sample of 20 questions of each FinanceBench question type (seed 0).

| System | Correct |
|---|---|
| Same model, no filing (closed book) | 5 / 60 (8.3%) |
| **RAG pipeline** | **12 / 60 (20.0%)** |
| RAG, when the right page was retrieved | 10 / 19 (52.6%) |
| RAG, when the right page was missed | 2 / 41 (4.9%) |

**How answers were graded:** a larger local model (`Qwen2.5-7B-Instruct`) compared each answer with the expert answer. Every grade was then checked a second time by Claude (an AI assistant) against the expert answer, with strict rules: the conclusion and the number must match, wrong units count as wrong, and an answer cut off before its final number counts as wrong. The two graders agreed on 115 of 120 grades (95.8%). The table uses the second review; the automatic judge gives 23.3% for RAG and 10.0% for closed book. Every grade is in `results/review.csv`.

## What the results show

- **Retrieval is the bottleneck.** When the right page reaches the model, it answers about half the questions correctly. When it doesn't, it almost never does. Improving retrieval matters more than using a bigger model.
- **It refuses rather than inventing.** When the evidence page was missed, the model answered "Not found in the filing" 78% of the time instead of making up a number. That's the safer failure mode in finance. The closed-book model, by contrast, often gave confident but wrong figures.
- **Query expansion helped most.** It raised Hit@10 from 36.7% to 45.3% for hybrid retrieval.
- **For context:** in the FinanceBench paper, GPT-4-Turbo with a shared vector store got 19% right and 50% with a vector store per document. Those are different setups and much larger models, so the numbers aren't directly comparable.

## Limitations

- Answers were scored on 60 of the 150 questions, because generation is slow on CPU.
- Page-level hit rate is strict: an answer can sometimes be found on a different page from the one the expert cited.
- Some long calculations ran out of tokens before their final number (200-token limit).
- Small models struggle with multi-step ratios such as the cash conversion cycle.

## Next steps

Table-aware chunking (keeping financial statements whole), a cross-encoder re-ranker, routing questions to the right statement section, and a larger generator.

## Run it

```bash
pip install -r requirements.txt
python download.py                       # 84 filing PDFs, FinanceBench and the three GGUF models
python rag.py 3M_2018_10K "What was 3M's FY2018 capital expenditure?"
python evaluate.py retrieval   # all 150 questions
python evaluate.py generate    # 60-question sample (slow on CPU)
python evaluate.py grade
python evaluate.py report
python make_figure.py
```

## Files

- `rag.py`: ingestion, query expansion, hybrid retrieval, answering
- `evaluate.py`: retrieval, generation, grading and report stages
- `results/`: retrieval hits, every answer with its retrieved pages, grades, `review.csv` and `summary.json`

Data: FinanceBench by Patronus AI (open-source sample); filings are public SEC documents.
