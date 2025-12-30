import sys
import modal

# ─────────────────────────────────────────────
# MODAL APP
# ─────────────────────────────────────────────
app = modal.App("bearing-fault-inference")

image = (
    modal.Image.debian_slim()
    .pip_install(
        "torch",
        "transformers",
        "unsloth",
        "datasets",
        "accelerate",
    )
)

VOLUME_PATH = "/root/storage"
vol = modal.Volume.from_name("bearing-storage", create_if_missing=True)

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
DATA_PATH = f"{VOLUME_PATH}/dataset_local_optimized.jsonl"
MODEL_PATH = f"{VOLUME_PATH}/run_v2/model_final"

# ─────────────────────────────────────────────
# LABELS
# ─────────────────────────────────────────────
LABELS = [
    "Normal Baseline State",
    "Ball Fault",
    "Inner Race Fault",
    "Outer Race Fault",
    "Combined Fault",
]

# ─────────────────────────────────────────────
# TEST FUNCTION
# ─────────────────────────────────────────────
@app.function(
    image=image,
    gpu="A100",
    volumes={VOLUME_PATH: vol},
    timeout=60 * 20,
)
def test_model():
    import torch
    from unsloth import FastLanguageModel
    from datasets import load_dataset
    import numpy as np

    print("🧪 Loading fine-tuned model...")

    model, tokenizer = FastLanguageModel.from_pretrained(
        MODEL_PATH,
        max_seq_length=2048,
        load_in_4bit=True,
    )

    FastLanguageModel.for_inference(model)
    model.eval()

    dataset = load_dataset(
        "json",
        data_files=DATA_PATH,
        split="train",
    ).shuffle(seed=42).select(range(5))

    print(f"📚 Testing on {len(dataset)} real samples\n")

    for i, sample in enumerate(dataset):

        # 🔑 IMPORTANT : réduire l'entrée
        input_text = sample["input"]
        values = input_text.split(",")[:1024]   # 🔒 1 seule fenêtre
        values = np.array(values, dtype=float)

        features = f"""
RMS={np.sqrt(np.mean(values**2)):.4f}
Kurtosis={np.mean((values - np.mean(values))**4) / (np.std(values)**4 + 1e-8):.2f}
CrestFactor={np.max(np.abs(values)) / (np.sqrt(np.mean(values**2)) + 1e-8):.2f}
"""

        prompt = f"""You are a bearing fault classifier.

Return ONLY ONE label from this list.
Do NOT explain.
Do NOT output numbers.
Do NOT output anything else.

Labels:
Normal Baseline State
Ball Fault
Inner Race Fault
Outer Race Fault
Combined Fault

Input features:
{features}

Answer:
"""

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to("cuda")

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=3,
                do_sample=False,
                temperature=0.0,
                top_p=1.0,
            )

        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
        prediction = decoded.split("Answer:")[-1].strip().split("\n")[0]

        print("────────────────────────────────────────")
        print(f"🧪 SAMPLE {i+1}")
        print(f"🎯 EXPECTED : {sample['output']}")
        print(f"🤖 PREDICTED: {prediction}")

    print("\n✅ TEST TERMINÉ")