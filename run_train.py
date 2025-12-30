import modal
import os
import sys

# --- 1. CONFIGURATION ---
APP_NAME = "projet-walid-rebuild-force" # Nouveau nom
VOL_NAME = "walid-storage-v1"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

# --- IMAGE AVEC RECONSTRUCTION FORCÉE ---
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git")
    # --- INSTALL PYTORCH + TORCHVISION CUDA (OBLIGATOIRE) ---
    .run_commands(
        "pip install --no-cache-dir "
        "torch==2.3.0+cu121 "
        "torchvision==0.18.0+cu121 "
        "--extra-index-url https://download.pytorch.org/whl/cu121"
    )
    # --- STACK LLM ---
    .run_commands(
        "pip install --no-cache-dir "
        "xformers transformers datasets trl peft accelerate bitsandbytes"
    )
    # --- UNSLOTH ---
    .run_commands(
        "pip install --no-cache-dir "
        "'unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git'"
    )
    # --- FORCE REBUILD ---
    .run_commands("echo 'CUDA torchvision OK - FORCE REBUILD 29 Dec'")
)



# --- CHEMINS ---
VOLUME_MOUNT_PATH = "/root/storage"
REMOTE_DATA_PATH = f"{VOLUME_MOUNT_PATH}/dataset.jsonl"
REMOTE_CHECKPOINT_DIR = f"{VOLUME_MOUNT_PATH}/checkpoints"
REMOTE_MODEL_FINAL = f"{VOLUME_MOUNT_PATH}/model_final"
LOCAL_FILENAME = "dataset_local_optimized.jsonl"

# --- 2. FONCTION D'UPLOAD ---
@app.function(volumes={VOLUME_MOUNT_PATH: vol})
def upload_dataset_bytes(file_content):
    print(f"📥 Réception de {len(file_content) / 1024 / 1024:.2f} MB...")
    os.makedirs(os.path.dirname(REMOTE_DATA_PATH), exist_ok=True)
    with open(REMOTE_DATA_PATH, "wb") as f_remote:
        f_remote.write(file_content)
    vol.commit()
    print(f"✅ SUCCÈS : Fichier sauvegardé sur le Volume à : {REMOTE_DATA_PATH}")
    return True

# --- 3. FONCTION D'ENTRAÎNEMENT ---
@app.function(
    image=image,
    gpu="A100",        
    timeout=86400, 
    volumes={VOLUME_MOUNT_PATH: vol}
)
def train_model():
    # Importations locales (C'est ici que l'erreur se produisait avant)
    import torch
    import torchvision # On vérifie explicitement l'import
    from unsloth import FastLanguageModel
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from datasets import load_dataset
    import glob
    import torch, torchvision
    

    print("Torch:", torch.__version__)
    print("Torchvision:", torchvision.__version__)
    print("CUDA:", torch.cuda.is_available())


    # --- CHECKPOINTS ---
    latest_checkpoint = None
    if os.path.exists(REMOTE_CHECKPOINT_DIR):
        checkpoints = glob.glob(os.path.join(REMOTE_CHECKPOINT_DIR, "checkpoint-*"))
        if checkpoints:
            latest_checkpoint = max(checkpoints, key=os.path.getctime)
            print(f"🔄 Checkpoint trouvé : {latest_checkpoint}")

    # A. Modèle (Quantized)
    max_seq_length = 2048
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "unsloth/llama-3-8b-bnb-4bit",
        max_seq_length = max_seq_length,
        dtype = None,
        load_in_4bit = True, 
    )

    # B. LoRA + DoRA
    model = FastLanguageModel.get_peft_model(
        model,
        r = 128,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj",],
        lora_alpha = 32,
        lora_dropout = 0,
        bias = "none",
        use_gradient_checkpointing = "unsloth", 
        random_state = 3407,
        use_dora = True, 
    )

    # C. Data
    alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""

    def formatting_prompts_func(examples):
        instructions = examples["instruction"]
        inputs       = examples["input"]
        outputs      = examples["output"]
        texts = []
        for instruction, input, output in zip(instructions, inputs, outputs):
            text = alpaca_prompt.format(instruction, input, output) + tokenizer.eos_token
            texts.append(text)
        return { "text" : texts, }

    if not os.path.exists(REMOTE_DATA_PATH):
        return "Erreur: Données manquantes."
    
    dataset = load_dataset("json", data_files={"train": REMOTE_DATA_PATH}, split="train")
    dataset = dataset.map(formatting_prompts_func, batched = True)

    # D. Trainer
    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        dataset_text_field = "text",
        max_seq_length = max_seq_length,
        dataset_num_proc = 2,
        packing = False,
        args = TrainingArguments(
            per_device_train_batch_size = 8,
            gradient_accumulation_steps = 2,
            warmup_steps = 10,
            num_train_epochs = 1,
            learning_rate = 2e-4,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            optim = "adamw_8bit",
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = REMOTE_CHECKPOINT_DIR,
            save_strategy = "steps",
            save_steps = 50,
            save_total_limit = 2,
            logging_steps = 5,
        ),
    )

    trainer.train(resume_from_checkpoint=latest_checkpoint if latest_checkpoint else False)

    print("💾 Sauvegarde...")
    model.save_pretrained(REMOTE_MODEL_FINAL)
    tokenizer.save_pretrained(REMOTE_MODEL_FINAL)
    vol.commit()
    print("✅ FINI.")

# --- MAIN ---
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        print("🚀 Lancement (Rebuild forcé)...")
        with app.run(detach=True):
            train_model.spawn()
            print("✅ Lancé ! Vérifiez les logs, vous devriez voir 'Building image'...")
    else:
        # Si on lance sans argument, on fait juste l'upload pour tester
        print("Usage: py train.py train")