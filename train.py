import modal
import os
import sys

# ========= CONFIG =========
APP_NAME = "projet-walid-final"
VOL_NAME = "walid-storage-v1"
RUN_NAME = "run_v2"   # 👈 CHANGE ICI POUR CHAQUE NOUVEAU RUN

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

# ========= IMAGE =========
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git")
    .pip_install(
        "torch",
        "torchvision",
        "xformers",
        "transformers",
        "datasets",
        "trl",
        "peft",
        "accelerate",
        "bitsandbytes",
        "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
    )
    .env({"UNSLOTH_DISABLE_VISION": "1"})
)

# ========= PATHS =========
VOLUME_PATH = "/root/storage"
DATA_PATH = f"{VOLUME_PATH}/dataset.jsonl"

RUN_PATH = f"{VOLUME_PATH}/{RUN_NAME}"
CHECKPOINT_DIR = f"{RUN_PATH}/checkpoints"
MODEL_DIR = f"{RUN_PATH}/model_final"

LOCAL_DATASET = "dataset_local_optimized.jsonl"

# ========= UPLOAD =========
@app.function(volumes={VOLUME_PATH: vol})
def upload_dataset_bytes(data: bytes):
    os.makedirs(VOLUME_PATH, exist_ok=True)
    with open(DATA_PATH, "wb") as f:
        f.write(data)
    vol.commit()
    print("✅ Dataset uploaded")

# ========= TRAIN =========
@app.function(
    image=image,
    gpu="A100",
    timeout=86400,
    volumes={VOLUME_PATH: vol},
)
def train_model():
    import torch
    from unsloth import FastLanguageModel
    from datasets import load_dataset
    from transformers import TrainingArguments
    from trl import SFTTrainer
    import glob

    print(f"🚀 Training started in {RUN_NAME}")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 🔄 Resume ONLY from this run
    latest_ckpt = None
    ckpts = glob.glob(f"{CHECKPOINT_DIR}/checkpoint-*")
    if ckpts:
        latest_ckpt = max(ckpts, key=os.path.getctime)
        print(f"🔄 Resuming from {latest_ckpt}")
    else:
        print("🆕 Fresh run (no checkpoint found)")

    model, tokenizer = FastLanguageModel.from_pretrained(
        "unsloth/llama-3-8b-bnb-4bit",
        max_seq_length=2048,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=64,                    # ⬅️ plus rapide que 128
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        target_modules=[
            "q_proj","k_proj","v_proj","o_proj",
            "gate_proj","up_proj","down_proj"
        ],
    )

    prompt = """### Instruction:
{}

### Input:
{}

### Response:
{}"""

    def format_fn(examples):
        texts = [
            prompt.format(i, inp, out) + tokenizer.eos_token
            for i, inp, out in zip(
                examples["instruction"],
                examples["input"],
                examples["output"],
            )
        ]
        return {"text": texts}

    dataset = load_dataset("json", data_files=DATA_PATH, split="train")
    dataset = dataset.map(format_fn, batched=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        args=TrainingArguments(
            output_dir=CHECKPOINT_DIR,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            num_train_epochs=1,
            warmup_ratio=0.05,
            logging_steps=20,
            save_steps=500,
            save_total_limit=2,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            report_to="none",
        ),
    )

    trainer.train(resume_from_checkpoint=latest_ckpt)

    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    vol.commit()

    print("✅ Training finished")
# ========= TEST =========
@app.function(
    image=image,
    gpu="A100",
    volumes={VOLUME_PATH: vol},
)
def test_model_on_real_data(n_samples: int = 5):
    import json
    import random
    import torch
    from unsloth import FastLanguageModel

    print("🧪 Loading fine-tuned model...")

    # 1️⃣ Charger modèle + LoRA
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/llama-3-8b-bnb-4bit",
        max_seq_length=2048,
        load_in_4bit=True,
    )

    model.load_adapter(MODEL_DIR)
    model.eval()

    # 2️⃣ Charger dataset réel
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    samples = random.sample(data, min(n_samples, len(data)))

    print(f"📚 Testing on {len(samples)} real samples\n")

    # 3️⃣ Boucle de test
    for idx, example in enumerate(samples, 1):
        instruction = example["instruction"]
        input_text = example["input"]
        expected = example["output"]

        prompt = f"""### Instruction:
{instruction}

### Input:
{input_text}

### Response:
"""

        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=64,
                temperature=0.3,
                top_p=0.9,
                do_sample=True,
            )

        prediction = tokenizer.decode(
            output[0],
            skip_special_tokens=True
        ).split("### Response:")[-1].strip()

        print("────────────────────────────────────────")
        print(f"🧪 SAMPLE {idx}")
        print(f"🎯 EXPECTED : {expected}")
        print(f"🤖 PREDICTED: {prediction}")
        print("────────────────────────────────────────\n")

@app.function(volumes={VOLUME_PATH: vol})
def download_model():
    import shutil
    import os

    src = MODEL_DIR          # ✅ CORRECTION ICI
    dst = "/tmp/model_final"

    if not os.path.exists(src):
        raise RuntimeError(f"❌ Model not found at {src}")

    if os.path.exists(dst):
        shutil.rmtree(dst)

    shutil.copytree(src, dst)
    print("✅ Model copied to /tmp/model_final")


# ========= ENTRY =========
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python train.py upload")
        print("  python train.py train")
        print("  python train.py test")
        sys.exit(0)

    if sys.argv[1] == "upload":
        with open(LOCAL_DATASET, "rb") as f:
            data = f.read()
        with app.run():
            upload_dataset_bytes.remote(data)

    elif sys.argv[1] == "train":
        with app.run(detach=True):
            train_model.spawn()
            print("🔥 Training launched on Modal")

    elif sys.argv[1] == "test":
        with app.run():
            test_model_on_real_data.remote(5)
    elif sys.argv[1] == "download":
        with app.run():
            download_model.remote()

    else:
        print("❌ Commande inconnue")
        print("Usage:")
        print("  python train.py upload")
        print("  python train.py train")
        print("  python train.py test")
