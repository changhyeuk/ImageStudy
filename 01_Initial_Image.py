import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Parameters
# -----------------------------
pixel_size_um = 14.8        # 픽셀 크기 (마이크로미터)
shape = (512, 512)          # 영상 크기 (행, 열)
dtype = np.uint16           # 데이터 타입 (16비트 정수)

img = np.full(shape, 3000, dtype=dtype)
# Gaussian noise 생성
sigma = 50
noise = np.random.normal(0, sigma, size=shape)

# 더하기 (float으로 변환 후, clip → uint16 변환)
noisy_img = np.clip(img.astype(np.float64) + noise, 0, 65535).astype(np.uint16)

vmin, vmax = noisy_img.min(), noisy_img.max()
plt.imshow(noisy_img, cmap='gray', vmin=vmin, vmax=vmax)
plt.title("Constant 3000 + Gaussian noise (σ=50)")

plt.colorbar()
plt.show()


