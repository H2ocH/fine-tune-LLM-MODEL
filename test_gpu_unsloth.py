import modal
import os

app = modal.App("walid-unsloth-stable")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git")
    .env({
        # 🔥 Désactive totalement torchvision / vision
        "UNSLOTH_DISABLE_VISION": "1",
    })
    .run_commands(
        # Torch STABLE (pas nightly)
        "pip install --no-cache-dir torch==2.3.0+cu121 "
        "--index-url https://download.pytorch.org/whl/cu121",

        # Unsloth STABLE (pas colab-new)
        "pip install --no-cache-dir unsloth",

        # Dépendances LLM
        "pip install --no-cache-dir transformers accelerate bitsandbytes"
    )
)

@app.function(image=image, gpu="A10G")
def test_unsloth():
    import torch
    from unsloth import FastLanguageModel

    print("Torch:", torch.__version__)
    print("CUDA:", torch.cuda.is_available())
    print("🦥 Unsloth STABLE READY")

if __name__ == "__main__":
    with app.run():
        test_unsloth()
