from PIL import Image
import tqdm
from pathlib import Path
from transformers import pipeline
import numpy as np

INPUT_DIR = "/data/raid_ssd/schoerob/DELIVER/img"
OUTPUT_DIR = "/data/raid_ssd/schoerob/DELIVER/pseudo_depth_dav2"
VERBOSE = False

img_folder = Path(INPUT_DIR)

img_list = list(sorted(img_folder.glob("*/*/*/*.png"))) #[:10]
pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Large-hf")

if not VERBOSE:
    img_list = tqdm.tqdm(img_list)

for img_path in img_list:
    depth_path = Path(
        str(img_path).replace("DELIVER/img", "DELIVER/pseudo_depth_dav2")
    )

    img_pil = Image.open(img_path)
    depth = pipe(img_pil)["depth"]


    depth_path.parent.mkdir(parents=True, exist_ok=True)
    depth.save(depth_path)

    if VERBOSE:
        depth_np = np.array(depth)
        print("Min / Max: ", depth_np.min(), "/", depth_np.max())
        print(img_path)
        print(depth_path)