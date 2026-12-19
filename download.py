"""Download FinanceBench, its filing PDFs and the GGUF models used here."""
from pathlib import Path
from urllib.request import urlretrieve

from datasets import load_dataset
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).parent
(ROOT / "data/pdfs").mkdir(parents=True, exist_ok=True)
qa = load_dataset("PatronusAI/financebench", split="train").to_pandas()
qa.to_parquet(ROOT / "data/financebench.parquet")
for doc in sorted(qa.doc_name.unique()):
    out = ROOT / "data/pdfs" / f"{doc}.pdf"
    if not out.exists():
        urlretrieve(f"https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/{doc}.pdf", out)
for repo, f in [("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf"),
                ("bartowski/Qwen2.5-7B-Instruct-GGUF", "Qwen2.5-7B-Instruct-Q4_K_M.gguf"),
                ("CompendiumLabs/bge-small-en-v1.5-gguf", "bge-small-en-v1.5-f16.gguf")]:
    hf_hub_download(repo, f, local_dir=ROOT / "models")
