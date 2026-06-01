# prepare_data.py — IMPROVED VERSION
import json

input_file = "data/EMNLP_dataset/dialogues_text.txt"

pairs = []
skipped = 0

with open(input_file, "r", encoding="utf-8") as f:
    for line in f:
        dialogs = line.strip().split("__eou__")
        dialogs = [d.strip() for d in dialogs if d.strip()]

        for i in range(len(dialogs) - 1):
            instruction = dialogs[i]
            response    = dialogs[i + 1]

            # ── Quality filters (NEW) ──────────────────────
            # Skip pairs that are too short to be meaningful
            if len(instruction.split()) < 4 or len(response.split()) < 4:
                skipped += 1
                continue

            # Skip pairs that are too long for context window
            if len(instruction.split()) > 100 or len(response.split()) > 150:
                skipped += 1
                continue

            # Skip responses that are just questions with no support
            if response.count("?") > 2:
                skipped += 1
                continue

            pairs.append({
                "instruction": instruction,
                "response":    response
            })

# ── Format for empathetic counseling persona (NEW) ────────
def format_for_counseling(pair):
    return {
        "instruction": pair["instruction"],
        "response":    pair["response"],

        # Full prompt the model will learn from
        "text": (
            "<|system|>\n"
            "You are Aida, a warm and empathetic counseling companion. "
            "Listen carefully, validate feelings, and respond like a caring close friend. "
            "Never give unsolicited advice. Ask one gentle question at a time.\n"
            "<|user|>\n"
            f"{pair['instruction']}\n"
            "<|assistant|>\n"
            f"{pair['response']}"
        )
    }

formatted = [format_for_counseling(p) for p in pairs[:2000]]

with open("data/train.json", "w", encoding="utf-8") as f:
    json.dump(formatted, f, indent=2, ensure_ascii=False)

print(f"Saved:   {len(formatted)} pairs")
print(f"Skipped: {skipped} low quality pairs")

# Preview first example
print("\nSample training entry:")
print(formatted[0]["text"])