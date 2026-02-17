"""
run_llm_on_combined_streamlit.py

Workflow:
run_combined_analysis.py → structured result
→ feeds into LegalReasoningEngine
→ prints final LLM reasoning output in Streamlit UI
"""

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, logging
from llm_engine import LegalReasoningEngine
import run_combined_analysis  # must expose run(query: str) -> dict

# Suppress Hugging Face warnings
logging.set_verbosity_error()

# ---------------- LLM CLIENT ---------------- #

@st.cache_resource(show_spinner=True)
def load_llm(model_name="google/flan-t5-base", device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.to(device)
    return tokenizer, model, device


class FlanT5LLMClient:
    """
    Flexible LLM client using Google Flan-T5-Base.
    Dynamically adjusts retrieval input to produce desired answer length.
    """
    def __init__(self, tokenizer, model, device, max_input_chars=2000):
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self.max_input_chars = max_input_chars  # Max input text length

    def generate(self, structured_input, max_length=512, target_sentences=6) -> str:
        """
        Generate a structured legal answer with a target number of sentences.
        """

        if isinstance(structured_input, dict):
            query_text = structured_input.get("query", "")
            retrievals = structured_input.get("retrieval_results", [])

            # Dynamically select enough retrieval text for desired output
            input_text = f"Legal Query: {query_text}\n\nRelevant retrieved legal documents:\n"
            total_chars = 0
            for idx, r in enumerate(retrievals, 1):
                acts = ", ".join(r.get("acts", []))
                sections = ", ".join(r.get("sections", []))
                citations = ", ".join(r.get("citations", []))
                text_snippet = r.get("text", "")

                # Limit snippet length to max_input_chars divided among docs
                allowed_chars = (self.max_input_chars - total_chars) // max(len(retrievals),1)
                snippet = text_snippet[:allowed_chars] + ("..." if len(text_snippet) > allowed_chars else "")
                total_chars += len(snippet)

                input_text += (
                    f"\n--- Document {idx} ---\n"
                    f"Acts: {acts}\n"
                    f"Sections: {sections}\n"
                    f"Citations: {citations}\n"
                    f"Text: {snippet}\n"
                )

                if total_chars >= self.max_input_chars:
                    break
        else:
            input_text = str(structured_input)

        # Instruction prompt with target sentence guidance
        prompt = (
            "You are a highly experienced legal expert. Analyze the legal query and retrieved cases.\n"
            f"Provide a detailed answer in approximately {target_sentences} sentences.\n"
            "1. List applicable acts and sections with explanation.\n"
            "2. Summarize relevant points from cases without repeating sentences.\n"
            "3. Give clear reasoning and practical implications.\n\n"
            f"{input_text}\n\n"
            "Answer in a clear, structured manner."
        )

        # Tokenize and generate
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, padding=True).to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_length=max_length,
            do_sample=True,
            temperature=0.5,
            top_p=0.9,
            repetition_penalty=2.0,
            num_beams=4,
            early_stopping=True
        )

        decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return decoded

# ---------------- STREAMLIT UI ---------------- #

def main():
    st.set_page_config(page_title="⚖️ LawAid LLM Legal Assistant", layout="wide")
    st.title("⚖️ LawAid — AI Legal Reasoning")
    st.markdown(
        """
        Enter a legal query and get structured reasoning output.
        Powered by Google Flan-T5-Base.
        """
    )

    # Load LLM and engine
    tokenizer, model, device = load_llm()
    llm_client = FlanT5LLMClient(tokenizer, model, device)
    engine = LegalReasoningEngine(llm_client)

    query = st.text_area("🔎 Enter Legal Query", height=100)

    if st.button("Generate Legal Explanation") and query.strip():
        with st.spinner("Running analysis and generating LLM output..."):
            try:
                combined_output = run_combined_analysis.run(query.strip())

                if not combined_output:
                    st.warning("No structured result returned from combined analysis.")
                else:
                    # Generate human-readable legal reasoning
                    final_answer = engine.generate(combined_output)
                    st.subheader("🧠 Final LLM Legal Explanation")
                    st.markdown(final_answer)  # preserves line breaks

            except Exception as e:
                st.error(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
