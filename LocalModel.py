from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Resolve relative to this file so the script works from any working directory.
model_folder = Path(__file__).parent / "models" / "Qwen2.5"

tokenizer = AutoTokenizer.from_pretrained(model_folder, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(model_folder, local_files_only=True)

# History is sent every turn so Qwen remembers recent context; capped so
# prompts stay short and replies stay fast. Keep it even (question + answer pairs).
MAX_HISTORY_MESSAGES = 6
messages = []

print("Chat with Qwen. Type 'exit' or 'quit' to stop.\n")

while True:
    try:
        question = input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        # Ctrl+C / Ctrl+D should end the chat cleanly instead of showing a traceback.
        print("\nBye!")
        break

    if not question:
        continue
    if question.lower() in ("exit", "quit"):
        print("Bye!")
        break

    messages.append({"role": "user", "content": question})

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=1000)

    # Decode only the new answer, skipping the prompt and earlier history.
    answer_tokens = output[0, inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()
    print("Qwen:", answer, "\n")

    messages.append({"role": "assistant", "content": answer})
    messages = messages[-MAX_HISTORY_MESSAGES:]