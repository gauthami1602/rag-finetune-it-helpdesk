# RAG + LoRA Fine-Tune — 1 Hour Build

A small, hands-on RAG pipeline over an IT-helpdesk knowledge base, paired with a
LoRA-fine-tuned Qwen2.5-0.5B-Instruct model that answers in a consistent
helpdesk tone. Retrieval gives it facts; fine-tuning gives it style.

## Project layout

```
rag-finetune-project/
├── data/
│   └── knowledge_base.json     # sample IT helpdesk docs (swap with real Kaggle CSV)
├── rag/
│   ├── rag_pipeline.py         # chunk -> embed -> FAISS index -> retrieve
│   └── generate.py             # retrieval + LLM generation (base or fine-tuned)
├── finetune/
│   └── synthetic_qa.json       # 24 synthetic Q&A pairs for LoRA fine-tuning
├── notebooks/
│   └── finetune_qwen_lora.ipynb # run this in Google Colab (free T4 GPU)
└── requirements.txt
```

## Step-by-step (run this order)

### 1. Local setup (Cursor / terminal)

```bash
cd rag-finetune-project
pip install -r requirements.txt
```

### 2. (Optional but recommended) Swap in the real Kaggle dataset

Download **Sample RAG Knowledge Item Dataset** from Kaggle:
https://www.kaggle.com/datasets/dkhundley/sample-rag-knowledge-item-dataset

It's the same IT-helpdesk style content `data/knowledge_base.json` already
mimics, just from the real source. If you download it, convert its rows to
match the `{"id", "title", "content"}` schema in `knowledge_base.json`
(a quick pandas script works — ask me and I'll write it once you have the file).

If you don't swap it in, everything below still works with the included
sample data.

### 3. Build the RAG index

```bash
cd rag
python rag_pipeline.py
```

This chunks the docs, embeds them with `all-MiniLM-L6-v2`, builds a FAISS
index, saves it to `data/index/`, and runs 3 test queries so you can see
retrieval working.

### 4. Fine-tune in Colab

1. Open `notebooks/finetune_qwen_lora.ipynb` in Google Colab
   (Colab: File -> Upload Notebook, or drag it into colab.research.google.com)
2. Set the runtime to **T4 GPU**: Runtime -> Change runtime type -> T4 GPU
3. Run all cells top to bottom
4. When prompted, upload `finetune/synthetic_qa.json`
5. Training takes ~2-5 minutes on this tiny dataset
6. The last cell downloads `lora-adapter.zip`

### 5. Bring the fine-tuned adapter back locally

Unzip `lora-adapter.zip` so its contents land at:

```
rag-finetune-project/finetune/lora-adapter/
```

### 6. Run the full RAG + fine-tuned generation loop

```bash
cd rag
python generate.py
```

It auto-detects the adapter and tells you whether it's using the BASE or
FINE-TUNED model. Ask it things like:

- "How do I reset my PIN?"
- "My VPN won't connect, what do I do?"
- "How do I report a phishing email?"

### 7. "Perfecting" it (in the time you have left)

Quick wins, roughly in order of effort-to-payoff:

- **Compare base vs fine-tuned** answers side by side on the same 5 questions
- **Tune `TOP_K`** in `rag_pipeline.py` (try 2 vs 3 vs 5 retrieved chunks)
- **Tune chunk size** (`CHUNK_SIZE`/`CHUNK_OVERLAP`) if answers miss context
- **Add more synthetic Q&A pairs** if fine-tuned answers feel generic (even
  10-15 more targeted examples can visibly shift tone/format)
- **Try `r=16` in LoraConfig** for a slightly stronger adapter (still fast)
- **Lower generation temperature** (e.g. 0.3) if answers ramble

## Notes

- Embedding model, base LLM, and dataset are all free/open — no API keys, no
  cost, everything runs locally except the fine-tune step (Colab free tier).
- FAISS index is local — no vector DB server needed.
- If you swap in your own text files instead of the sample knowledge base,
  just update `data/knowledge_base.json` to the same `{id, title, content}`
  shape and re-run step 3.
