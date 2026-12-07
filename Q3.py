import numpy as np
from PIL import Image

from pathlib import Path

image_path = Path(__file__).parent / "sample.jpeg"
image = Image.open(image_path).convert("RGB")

image = image.resize((200, 200), Image.Resampling.BILINEAR)

array = np.asarray(image, dtype=np.float32) / 255.0

mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

array = (array - mean) / std

tensor = np.transpose(array, (2, 0, 1))[None, ...]

print("First normalized R value:", tensor[0, 0, 0, 0])
print("Rounded answer:", round(float(tensor[0, 0, 0, 0]), 3))