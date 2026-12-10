"""Download Depth Anything V2 Small (Apache-2.0, ~100 MB) into models/depth_anything_v2_small."""
from pathlib import Path

from huggingface_hub import snapshot_download

target = Path(__file__).resolve().parent / 'models' / 'depth_anything_v2_small'
snapshot_download('depth-anything/Depth-Anything-V2-Small-hf', local_dir=str(target),
                  allow_patterns=['config.json', 'model.safetensors', 'preprocessor_config.json'])
print('saved to', target)
