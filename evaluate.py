"""Evaluate Ask the 10-K on all 150 FinanceBench open-source questions.

Stage 1 (retrieval): does a retrieved chunk come from the gold evidence page?
  Compared for BM25 and hybrid retrieval, each with and without LLM query
  expansion, at k = 1, 3, 5, 10.
Stage 2 (answers): Qwen2.5-3B answers each question
  (a) closed-book, with no filing, and (b) with the top-4 passages from hybrid retrieval with query expansion.
Stage 3 (grading): a larger local model (Qwen2.5-7B-Instruct) compares each
  answer with the expert answer and returns CORRECT or INCORRECT.

Run stages separately: python evaluate.py retrieval | generate | grade | report
"""
import json
import sys
import time

import pandas as pd

from rag import ROOT, Index, answer, expand_query, load_llm

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
QA = pd.read_parquet(ROOT / "data/financebench.parquet")
# Answer generation runs on CPU (about a minute per question), so answers are
# generated and graded for a fixed stratified sample: 20 questions of each of
# FinanceBench's three question types (seed 0). Retrieval uses all 150.
SAMPLE = QA.groupby("question_type").sample(20, random_state=0)


def gold_pages(row) -> set[int]:
    return {int(e["evidence_page_num"]) for e in row.evidence}


def expansions() -> dict:
    """LLM query expansion for every question, computed once and saved."""
    path = OUT / "query_expansions.json"
    if not path.exists():
        llm = load_llm(str(ROOT / "models/qwen2.5-3b-instruct-q4_k_m.gguf"), n_ctx=1024)
        path.write_text(json.dumps({r.financebench_id: expand_query(llm, r.question) for r in QA.itertuples()}, indent=1))
    return json.loads(path.read_text())


def retrieval():
    idx = Index(ROOT / "data/pdfs", ROOT / "data/index")
    exp = expansions()
    rows = []
    for _, r in QA.iterrows():
        gold = gold_pages(r)
        for label, mode, e in (("bm25", "bm25", ""), ("bm25+expansion", "bm25", exp[r.financebench_id]),
                               ("hybrid", "hybrid", ""), ("hybrid+expansion", "hybrid", exp[r.financebench_id])):
            hits = idx.search(r.doc_name, r.question, k=10, mode=mode, expansion=e)
            for k in (1, 3, 5, 10):
                rows.append(dict(id=r.financebench_id, mode=label, k=k,
                                 hit=any(h.page in gold for h in hits[:k])))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "retrieval_hits.csv", index=False)
    print(df.pivot_table(index="mode", columns="k", values="hit", aggfunc="mean").round(3))


def generate():
    idx = Index(ROOT / "data/pdfs", ROOT / "data/index")
    llm = load_llm(str(ROOT / "models/qwen2.5-3b-instruct-q4_k_m.gguf"))
    exp = expansions()
    path = OUT / "answers.jsonl"
    done = {json.loads(l)["id"] for l in path.open()} if path.exists() else set()
    with path.open("a") as f:
        for _, r in SAMPLE.iterrows():
            if r.financebench_id in done:
                continue
            t = time.time()
            hits = idx.search(r.doc_name, r.question, k=4, expansion=exp[r.financebench_id])
            rag = answer(llm, r.question, hits)
            closed = answer(llm, r.question, None, max_tokens=80)
            f.write(json.dumps(dict(id=r.financebench_id, rag=rag, closed=closed,
                                    pages=[h.page + 1 for h in hits], secs=round(time.time() - t, 1))) + "\n")
            f.flush()


JUDGE = ("You grade answers to financial questions. Compare the CANDIDATE with the EXPERT answer. "
         "Mark CORRECT if the candidate reaches the same conclusion or the same number "
         "(allow rounding and equivalent units, e.g. $1,577 million = $1.58 billion). "
         "Mark INCORRECT if it is wrong, missing, or says it cannot find the answer. "
         "Reply with one word: CORRECT or INCORRECT.")


def grade():
    llm = load_llm(str(ROOT / "models/Qwen2.5-7B-Instruct-Q4_K_M.gguf"), n_ctx=2048)
    ans = {a["id"]: a for a in map(json.loads, (OUT / "answers.jsonl").open())}
    path = OUT / "grades.jsonl"
    done = {json.loads(l)["id"] for l in path.open()} if path.exists() else set()
    with path.open("a") as f:
        for _, r in SAMPLE.iterrows():
            if r.financebench_id in done or r.financebench_id not in ans:
                continue
            g = {"id": r.financebench_id}
            for system in ("rag", "closed"):
                msg = [{"role": "system", "content": JUDGE},
                       {"role": "user", "content": f"QUESTION: {r.question}\nEXPERT: {r.answer}\n"
                                                   f"CANDIDATE: {ans[r.financebench_id][system][:1500]}\nGrade:"}]
                out = llm.create_chat_completion(msg, max_tokens=4, temperature=0)
                g[system] = out["choices"][0]["message"]["content"].strip().upper().startswith("CORRECT")
            f.write(json.dumps(g) + "\n")
            f.flush()


def report():
    hits = pd.read_csv(OUT / "retrieval_hits.csv")
    grades = pd.DataFrame(map(json.loads, (OUT / "grades.jsonl").open())).merge(
        SAMPLE[["financebench_id", "question_type"]], left_on="id", right_on="financebench_id")
    ans = pd.DataFrame(map(json.loads, (OUT / "answers.jsonl").open()))
    summary = {
        "retrieval_questions": int(hits.id.nunique()),
        "answer_questions": len(grades),
        "retrieval_hit_at_k": {k: hits.query("k==@k").groupby("mode").hit.mean().round(3).to_dict() for k in (1, 3, 5, 10)},
        "answer_context_hit_at_4": round(float(ans[ans.id.isin(grades.id)].apply(
            lambda a: bool(set(a.pages) & {p + 1 for p in gold_pages(QA.set_index("financebench_id").loc[a.id])}), axis=1).mean()), 3),
        "accuracy": {"rag": round(grades.rag.mean(), 3), "closed_book": round(grades.closed.mean(), 3)},
        "accuracy_by_type": grades.groupby("question_type")[["rag", "closed"]].mean().round(3).to_dict(),
        "median_seconds_per_question": float(ans.secs.median()),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    {"retrieval": retrieval, "generate": generate, "grade": grade, "report": report}[sys.argv[1]]()
