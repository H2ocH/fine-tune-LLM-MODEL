import modal
import shutil

# Replace with your Modal volume name
VOLUME_NAME = "YOUR_VOLUME_NAME"  # TODO: Set your actual Modal volume name
REMOTE_PATH = "run_v2/model_final"
LOCAL_PATH = "model_final"  # Local destination filename

# Lookup the Modal volume
volume = modal.Volume.lookup(VOLUME_NAME)

# Mount the volume and copy the file
with volume.mount("/mnt/modal_volume"):
    shutil.copy(f"/mnt/modal_volume/{REMOTE_PATH}", LOCAL_PATH)

print(f"Downloaded {REMOTE_PATH} to {LOCAL_PATH}")
