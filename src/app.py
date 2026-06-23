"""
proj-llm-fine Inference App
===========================
CLI + Gradio interface for the fine-tuned LLM.

Usage:
  python src/app.py "give me libraries for llm training"     # CLI mode
  python src/app.py --ui                                      # Gradio UI mode
  python src/app.py --model path/to/model.gguf "question"     # GGUF model
  python src/app.py --adapter output/adapter-cpu-test "q"     # With LoRA adapter
  python src/app.py --verbose "q"                             # Show system prompt
"""

import argparse
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.prompt_builder import PromptBuilder

LLAMA_CPP_AVAILABLE = False
try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    pass


def parse_args():
    parser = argparse.ArgumentParser(description="proj-llm-fine Inference")
    parser.add_argument("question", nargs="*", help="Question to ask")
    parser.add_argument("--ui", action="store_true", help="Launch Gradio UI")
    parser.add_argument("--model", default=None, help="Path to GGUF model file")
    parser.add_argument("--adapter", default=None, help="Path to LoRA adapter directory")
    parser.add_argument("--hf-model", default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="HuggingFace model name (fallback)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    return parser.parse_args()


def load_model(model_path=None, adapter_path=None, hf_model_name=None):
    """Load the LLM - try GGUF first, fall back to HF transformers (+ LoRA)."""
    # Try GGUF
    if model_path and Path(model_path).exists():
        if not LLAMA_CPP_AVAILABLE:
            print("llama-cpp-python not installed. Trying HuggingFace...")
        else:
            try:
                from llama_cpp import Llama
                print(f"Loading GGUF model: {model_path}")
                return Llama(model_path, n_ctx=4096, n_threads=4, verbose=False), "gguf"
            except Exception as e:
                print(f"GGUF load failed: {e}. Trying HuggingFace...")

    # HuggingFace path
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = hf_model_name or "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"Loading HF model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto" if torch.cuda.is_available() else "cpu",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )

    # Apply LoRA adapter if provided
    if adapter_path and Path(adapter_path).exists():
        try:
            from peft import PeftModel
            print(f"Applying LoRA adapter: {adapter_path}")
            model = PeftModel.from_pretrained(model, adapter_path)
        except ImportError:
            print("peft not installed. Loading base model without adapter.")
        except Exception as e:
            print(f"Failed to load adapter: {e}. Using base model.")

    return (model, tokenizer), "hf"


def generate_response(model_obj, messages, mode="hf"):
    """Generate a response from the model."""
    if mode == "gguf":
        model = model_obj
        prompt = messages[-1]["content"]
        if len(messages) > 1:
            prompt = messages[0]["content"] + "\n\nUser: " + messages[-1]["content"]
        result = model(prompt, max_tokens=2048, temperature=0.7, stop=["User:", "\n\n\n"])
        return result["choices"][0]["text"].strip()

    # HF mode: use chat template
    model, tokenizer = model_obj
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    import torch
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2048,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()


def print_response(text):
    """Print response with formatting."""
    print("\n" + "=" * 60)
    print("Response:")
    print("=" * 60)
    print(text)
    print("=" * 60)


def cli_mode(args):
    """Run in CLI mode."""
    question = " ".join(args.question) if args.question else ""
    if not question:
        print("Usage: python src/app.py \"your question\"")
        print("   or: python src/app.py --ui")
        return

    builder = PromptBuilder()

    if args.verbose:
        print(f"Question: {question}")
        print(f"\nSystem prompt preview:\n{builder.build_system_prompt()[:500]}...\n")

    messages = builder.build_messages(question)
    print("Loading model...")
    model_obj, mode = load_model(args.model, args.adapter, args.hf_model)

    print("Generating response...")
    response = generate_response(model_obj, messages, mode=mode)
    print_response(response)


def ui_mode(args):
    """Run in Gradio UI mode."""
    try:
        import gradio as gr
    except ImportError:
        print("Gradio not installed. Install with: pip install gradio")
        sys.exit(1)

    # Pre-load model once for UI mode
    builder = PromptBuilder()
    print("Loading model (this may take a moment)...")
    model_obj, mode = load_model(args.model, args.adapter, args.hf_model)

    def answer(question, history):
        messages = builder.build_messages(question)
        return generate_response(model_obj, messages, mode=mode)

    print("Launching Gradio UI...")
    demo = gr.ChatInterface(
        fn=answer,
        title="proj-llm-fine: ML Library Q&A + Code Generator",
        description="Ask about library versions, pip install commands, or training scripts.",
        theme="soft",
    )
    demo.launch(share=False)


def main():
    args = parse_args()
    if args.ui:
        ui_mode(args)
    else:
        cli_mode(args)


if __name__ == "__main__":
    main()
