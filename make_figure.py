"""Draw the results figure from results/retrieval_hits.csv and results/review.csv."""
import matplotlib.pyplot as plt
import pandas as pd

hits = pd.read_csv("results/retrieval_hits.csv")
rev = pd.read_csv("results/review.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.5), gridspec_kw={"width_ratios": [1.15, 1]})
style = {"bm25": ("#9A9A9A", ":"), "bm25+expansion": ("#9A9A9A", "-"),
         "hybrid": ("#2E6DB4", ":"), "hybrid+expansion": ("#2E6DB4", "-")}
names = {"bm25": "Keyword (BM25)", "bm25+expansion": "Keyword + query expansion",
         "hybrid": "Hybrid (BM25 + embeddings)", "hybrid+expansion": "Hybrid + query expansion"}
for mode, g in hits.groupby("mode"):
    s = g.groupby("k").hit.mean() * 100
    c, ls = style[mode]
    a.plot(s.index, s.values, ls, color=c, marker="o", ms=4, lw=1.6, label=names[mode])
a.set_xticks([1, 3, 5, 10]); a.set_xlabel("Passages retrieved (k)"); a.set_ylabel("Questions with the evidence page found (%)")
a.set_title("Retrieval: all 150 questions", loc="left", fontsize=10); a.set_ylim(0, 50)
a.legend(frameon=False, fontsize=7.5, loc="upper left")
bars = {"No filing\n(closed book)": rev.review_closed.mean() * 100,
        "RAG,\nall questions": rev.review_rag.mean() * 100,
        f"RAG, right page\nfound (n={rev.context_has_gold.sum()})": rev[rev.context_has_gold].review_rag.mean() * 100,
        f"RAG, right page\nmissed (n={(~rev.context_has_gold).sum()})": rev[~rev.context_has_gold].review_rag.mean() * 100}
cols = ["#B0B0B0", "#2E6DB4", "#1B8A5A", "#C8553D"]
x = range(len(bars))
b.bar(x, list(bars.values()), color=cols, width=0.62)
for i, v in enumerate(bars.values()):
    b.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8.5)
b.set_xticks(list(x)); b.set_xticklabels(list(bars.keys()), fontsize=7)
b.set_ylabel("Answers correct (%)"); b.set_ylim(0, 65)
b.set_title("Answers: 60-question sample", loc="left", fontsize=10)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/results.png", dpi=200)
