import modal

app = modal.App("walid-gpu-torch")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .run_commands(
        "pip install --no-cache-dir "
        "torch==2.3.0+cu121 "
        "--extra-index-url https://download.pytorch.org/whl/cu121"
    )
)

@app.function(image=image, gpu="A10G")
def gpu_test():
    import torch
    print("Torch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

if __name__ == "__main__":
    with app.run():
        gpu_test()
