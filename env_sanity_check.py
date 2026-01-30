import torch
import torchvision
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from tqdm import tqdm

print("=== BASIC INFO ===")
print("Python OK")
print("Torch version:", torch.__version__)
print("Torchvision version:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)

print("\n=== NUMPY TEST ===")
x = np.random.randn(1000, 1000)
print("Numpy mean:", x.mean())

print("\n=== TORCH CPU TEST ===")
a = torch.randn(1000, 1000)
b = a @ a
print("Torch CPU matmul OK:", b.shape)

print("\n=== TORCH CUDA TEST ===")
if torch.cuda.is_available():
    a = torch.randn(1000, 1000, device="cuda")
    b = a @ a
    print("Torch CUDA matmul OK:", b.shape)

print("\n=== TORCHVISION TEST ===")
from torchvision.datasets import FashionMNIST
dataset = FashionMNIST(root="./data", train=True, download=True)
img, label = dataset[0]
print("Fashion-MNIST sample:", img.size, "label:", label)

print("\n=== SKLEARN TEST ===")
y_true = [0, 1, 1, 0]
y_pred = [0, 1, 0, 0]
print("Accuracy:", accuracy_score(y_true, y_pred))

print("\n=== MATPLOTLIB TEST ===")
plt.imshow(img, cmap="gray")
plt.title(f"Label: {label}")
plt.axis("off")
plt.show()

print("\n=== TQDM TEST ===")
for _ in tqdm(range(10), desc="Progress bar"):
    pass

print("\nALL TESTS PASSED ✅")
