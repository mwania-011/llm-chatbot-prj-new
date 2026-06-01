
import json
import torch
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

# ── Config 
MODEL_NAME  = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
OUTPUT_DIR  = "model/empathetic-counselor-v1"
MAX_LENGTH  = 512       # increased from 128
EPOCHS      = 3         # increased from 1
BATCH_SIZE  = 1
LORA_RANK   = 16        # increased from 8

print(f"Loading model: {MODEL_NAME}")
print(f"GPU available: {torch.cuda.is_available()}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token   

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype = torch.float16,
    device_map  = "auto"
)

# ── Load data 
with open("data/train.json") as f:
    data = json.load(f)

# Use the formatted text field 
texts = [{"text": d["text"]} for d in data]

# Split into train and eval 
split      = int(len(texts) * 0.9)
train_data = Dataset.from_list(texts[:split])
eval_data  = Dataset.from_list(texts[split:])

print(f"Train: {len(train_data)} | Eval: {len(eval_data)}")

# Tokenize 
def tokenize(example):
    tokens = tokenizer(
        example["text"],
        truncation    = True,
        padding       = "max_length",
        max_length    = MAX_LENGTH    # increased
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

train_data = train_data.map(tokenize)
eval_data  = eval_data.map(tokenize)

# LoRA config 
config = LoraConfig(
    r              = LORA_RANK,       # increased
    lora_alpha     = 32,              # increased
    target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"],  # more modules 
    lora_dropout   = 0.05,
    bias           = "none",
    task_type      = "CAUSAL_LM"
)

model = get_peft_model(model, config)
model.print_trainable_parameters()

# Training 
training_args = TrainingArguments(
    output_dir              = OUTPUT_DIR,
    per_device_train_batch_size = BATCH_SIZE,
    gradient_accumulation_steps = 4,       
    num_train_epochs        = EPOCHS,       
    learning_rate           = 2e-4,         
    logging_steps           = 10,
    save_strategy           = "epoch",
    evaluation_strategy     = "epoch",      
    load_best_model_at_end  = True,         
    fp16                    = torch.cuda.is_available(),
    report_to               = "none",       
)

trainer = SFTTrainer(
    model             = model,
    args              = training_args,
    train_dataset     = train_data,
    eval_dataset      = eval_data,          
    dataset_text_field = "text",
    max_seq_length    = MAX_LENGTH,
)

print("Starting training...")
trainer.train()

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Model saved to: {OUTPUT_DIR}")