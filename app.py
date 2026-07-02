"""
Streamlit UI for the RAG + LoRA fine-tuned IT helpdesk assistant.

Run with:
    streamlit run app.py
"""

import os
import sys

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Make sure we can import from the rag/ folder regardless of where streamlit is launched from
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "rag"))

from rag_pipeline import RagIndex, build_prompt  # noqa: E402

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = os.path.join(os.path.dirname(__file__), "finetune", "lora-adapter")
INDEX_PATH = os.path.join(os.path.dirname(__file__), "data", "index", "faiss.index")
META_PATH = os.path.join(os.path.dirname(__file__), "data", "index", "meta.json")

st.set_page_config(page_title="IT Helpdesk RAG Assistant", page_icon="🛠️", layout="centered")


@st.cache_resource(show_spinner=False)
def load_rag_index():
    rag = RagIndex()
    rag.load(INDEX_PATH, META_PATH)
    return rag


@st.cache_resource(show_spinner=False)
def load_model(use_adapter: bool):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    if use_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)

    if not torch.cuda.is_available():
        model = model.to("cpu")

    model.eval()
    return tokenizer, model


def generate_answer(tokenizer, model, prompt: str, max_new_tokens: int = 200, temperature: float = 0.7) -> str:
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
            temperature=temperature,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = output[0][input_ids.shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


# ---------------- UI ----------------

st.title("🛠️ IT Helpdesk RAG Assistant")
st.caption("Retrieval-augmented generation over IT helpdesk docs, powered by Qwen2.5-0.5B (base or LoRA fine-tuned).")

adapter_available = os.path.exists(ADAPTER_PATH)

with st.sidebar:
    st.header("Settings")
    if adapter_available:
        model_choice = st.radio(
            "Model",
            options=["Fine-tuned (LoRA)", "Base model"],
            index=0,
            help="Compare the fine-tuned adapter against the original base model.",
        )
        use_adapter = model_choice == "Fine-tuned (LoRA)"
    else:
        st.info("No fine-tuned adapter found. Using base model only.\n\nExpected at: finetune/lora-adapter/")
        use_adapter = False

    top_k = st.slider("Chunks to retrieve (top-k)", min_value=1, max_value=5, value=3)
    temperature = st.slider("Temperature", min_value=0.1, max_value=1.2, value=0.7, step=0.1)
    max_new_tokens = st.slider("Max answer length (tokens)", min_value=50, max_value=400, value=200, step=25)

    st.divider()
    st.caption("Knowledge base: 10 IT helpdesk articles (PIN reset, VPN, MFA, phishing, etc.)")

# Load resources once (cached)
with st.spinner("Loading embedding index..."):
    rag = load_rag_index()

with st.spinner(f"Loading {'fine-tuned' if use_adapter else 'base'} model... (first load can take a minute)"):
    tokenizer, model = load_model(use_adapter=use_adapter)

st.success(f"Ready — using {'🎯 FINE-TUNED' if use_adapter else '⚪ BASE'} model", icon="✅")

query = st.text_input("Ask an IT helpdesk question:", placeholder="e.g. How do I reset my PIN?")

col1, col2 = st.columns([1, 4])
with col1:
    ask_clicked = st.button("Ask", type="primary", use_container_width=True)

if ask_clicked and query.strip():
    retrieved = rag.retrieve(query, top_k=top_k)
    prompt = build_prompt(query, retrieved)

    with st.spinner("Generating answer..."):
        answer = generate_answer(tokenizer, model, prompt, max_new_tokens=max_new_tokens, temperature=temperature)

    st.subheader("Answer")
    st.write(answer)

    with st.expander("📚 Retrieved sources", expanded=False):
        for chunk, score in retrieved:
            st.markdown(f"**{chunk.title}** — similarity `{score:.3f}`")
            st.caption(chunk.text)

    with st.expander("🔍 Full prompt sent to the model", expanded=False):
        st.code(prompt, language="text")

elif ask_clicked:
    st.warning("Type a question first.")

st.divider()
st.caption("Try: \"How do I reset my PIN?\" · \"My VPN won't connect\" · \"How do I report a phishing email?\"")
