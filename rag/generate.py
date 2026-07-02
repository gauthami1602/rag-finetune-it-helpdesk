"""
Generation layer: takes a RAG prompt (retrieved context + query) and calls an LLM.

Works with either:
  - The base Qwen2.5-0.5B-Instruct model
  - Your LoRA fine-tuned adapter on top of it (set ADAPTER_PATH)

Run standalone (after rag_pipeline.py has built + saved the index):
  python rag/generate.py
"""

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag_pipeline import RagIndex, build_prompt

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = os.path.join(os.path.dirname(__file__), "..", "finetune", "lora-adapter")
INDEX_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "index", "faiss.index")
META_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "index", "meta.json")


def load_model(use_adapter: bool = False):
    print(f"Loading base model: {BASE_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    if use_adapter:
        if not os.path.exists(ADAPTER_PATH):
            raise FileNotFoundError(
                f"No adapter found at {ADAPTER_PATH}. Run the fine-tuning notebook first, "
                "or set use_adapter=False to use the base model."
            )
        from peft import PeftModel
        print(f"Loading LoRA adapter from: {ADAPTER_PATH} ...")
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)

    if not torch.cuda.is_available():
        model = model.to("cpu")

    model.eval()
    return tokenizer, model


def generate_answer(tokenizer, model, prompt: str, max_new_tokens: int = 200) -> str:
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    input_ids = inputs["input_ids"]

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = output[0][input_ids.shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def main():
    # Load RAG index (must have been built already by rag_pipeline.py)
    rag = RagIndex()
    rag.load(INDEX_PATH, META_PATH)

    use_adapter = os.path.exists(ADAPTER_PATH)
    tokenizer, model = load_model(use_adapter=use_adapter)
    print(f"\nUsing {'FINE-TUNED' if use_adapter else 'BASE'} model.\n")

    while True:
        query = input("\nAsk a question (or 'quit'): ").strip()
        if query.lower() in ("quit", "exit"):
            break

        retrieved = rag.retrieve(query)
        prompt = build_prompt(query, retrieved)
        answer = generate_answer(tokenizer, model, prompt)

        print("\n--- Retrieved sources ---")
        for c, score in retrieved:
            print(f"  [{score:.3f}] {c.title}")
        print("\n--- Answer ---")
        print(answer)


if __name__ == "__main__":
    main()
