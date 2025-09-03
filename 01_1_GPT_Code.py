import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter
from PIL import Image

# -----------------------------
# Config & dataclass
# -----------------------------
@dataclass
class Config:
    pixel_size_um: float = 14.8     # micrometers per pixel
    oversample: int = 8             # ESF super-sampling factor (ISO 12233 suggests >= 4)
    lsmooth_window: int = 31        # Savitzky-Golay window (odd)
    lsmooth_poly: int = 3           # Savitzky-Golay polynomial order
    apply_window: bool = True       # Apply Hann window before FFT
    roi: Tuple[int, int, int, int] = None  # (y0, y1, x0, x1); if None, auto=whole image

CFG = Config()

# -----------------------------
# Utilities
# -----------------------------
def load_u16_grayscale(path: str) -> np.ndarray:
    """Load image as numpy uint16 grayscale (scales 8/16-bit to native)."""
    im = Image.open(path)
    if im.mode not in ("I;16", "I;16B", "I;16L", "I", "L"):
        im = im.convert("I;16")
    arr = np.array(im)
    if arr.dtype != np.uint16:
        # Normalize/convert conservatively
        arr = arr.astype(np.float64)
        arr -= arr.min()
        if arr.max() > 0:
            arr = arr / arr.max()
        arr = (arr * 65535).round().astype(np.uint16)
    return arr

def generate_slanted_edge(shape=(512, 512),
                          angle_deg=5.0,
                          edge_gray_low=2000,
                          edge_gray_high=12000,
                          blur_sigma_px=1.2,
                          noise_sigma_adu=50,
                          seed=42) -> np.ndarray:
    """Generate synthetic slanted edge image (uint16)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.indices(shape)

    # Define an ideal line with given angle (through image center)
    cx, cy = (w-1)/2.0, (h-1)/2.0
    theta = np.deg2rad(angle_deg)
    # Line normal unit vector (nx, ny) pointing across the edge
    nx, ny = np.cos(theta), np.sin(theta)
    # Signed distance from each pixel to the line
    d = (xx - cx) * nx + (yy - cy) * ny

    # Create ideal step edge (Heaviside)
    img = np.where(d >= 0, edge_gray_high, edge_gray_low).astype(np.float64)

    # Blur (system PSF ~ Gaussian)
    if blur_sigma_px > 0:
        img = gaussian_filter(img, sigma=blur_sigma_px)

    # Add Gaussian noise (ADU)
    if noise_sigma_adu > 0:
        img += rng.normal(0, noise_sigma_adu, size=shape)

    # Clip to uint16
    img = np.clip(img, 0, 65535).astype(np.uint16)
    return img

def estimate_edge_line_least_squares(img: np.ndarray) -> Tuple[float, float]:
    """
    Rough edge-angle estimation using intensity gradient.
    Returns (theta_rad, c) for line: x*cos(theta) + y*sin(theta) = c  (normal form).
    """
    # Simple gradient magnitude thresholding to get edge pixels
    imgf = img.astype(np.float64)
    gy, gx = np.gradient(imgf)
    mag = np.hypot(gx, gy)
    thr = np.percentile(mag, 98.0)
    mask = mag > thr

    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        # Fallback: assume small angle if detection fails
        theta = np.deg2rad(5.0)
        c = (img.shape[1]-1)/2.0*np.cos(theta) + (img.shape[0]-1)/2.0*np.sin(theta)
        return theta, c

    # Fit line in normal form via principal direction of points
    # Center points
    x0, y0 = xs.mean(), ys.mean()
    X = np.stack([xs - x0, ys - y0], axis=1)
    # SVD
    _, _, vh = np.linalg.svd(X, full_matrices=False)
    # Edge direction is first principal component; normal is perpendicular
    direction = vh[0]              # along the edge
    normal = np.array([ -direction[1], direction[0] ])
    normal = normal / np.linalg.norm(normal)
    theta = np.arctan2(normal[1], normal[0])
    c = x0*np.cos(theta) + y0*np.sin(theta)
    return theta, c

def extract_esf(img: np.ndarray, theta: float, c: float, oversample: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract super-sampled ESF along the edge normal.
    - Project each pixel center to signed distance u = x*cos(theta) + y*sin(theta) - c
    - Bin intensities into fine bins (oversampling) to build ESF
    """
    h, w = img.shape
    yy, xx = np.indices(img.shape)
    u = xx*np.cos(theta) + yy*np.sin(theta) - c
    vals = img.astype(np.float64).ravel()
    u = u.ravel()

    # Define bins with oversampling
    u_min, u_max = np.percentile(u, [1, 99])  # robust range
    # base pixel pitch = 1.0 along u; with oversample, bin width = 1/oversample
    du = 1.0 / oversample
    bins = np.arange(u_min, u_max + du, du)
    idx = np.digitize(u, bins) - 1

    esf = np.zeros(len(bins), dtype=np.float64)
    cnt = np.zeros(len(bins), dtype=np.int64)
    np.add.at(esf, idx, vals)
    np.add.at(cnt, idx, 1)
    valid = cnt > 10  # avoid too sparse bins
    esf[valid] /= cnt[valid]
    # centers
    uc = bins

    # Keep only valid region
    return uc[valid], esf[valid]

def compute_lsf_from_esf(uc: np.ndarray, esf: np.ndarray,
                         sg_window: int, sg_poly: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Differentiate ESF to get LSF. Use Savitzky-Golay smoothing + derivative for noise robustness.
    """
    # Ensure odd window, <= len(esf)
    if sg_window >= len(esf):
        sg_window = len(esf) - (1 - len(esf)%2)  # make it odd and < len
        sg_window = max(5, sg_window | 1)        # at least 5, odd
    if sg_window % 2 == 0:
        sg_window += 1

    # Savitzky-Golay filter with derivative=1
    # dx is bin spacing (du) along u-axis
    if len(uc) < 2:
        raise RuntimeError("ESF too short for differentiation.")
    du = np.median(np.diff(uc))
    lsf = savgol_filter(esf, window_length=sg_window, polyorder=sg_poly, deriv=1, delta=du, mode='interp')

    return uc, lsf

def compute_mtf_from_lsf(uc: np.ndarray, lsf: np.ndarray, apply_window=True, oversample:int=1,
                         pixel_size_um: float = 14.8) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute MTF (magnitude of FFT of LSF), normalized at f=0.
    Returns (freq_cyc_per_mm, mtf, mtf50_cyc_per_mm)
    """
    # Optional window to reduce ringing (Hann)
    y = lsf.copy()
    if apply_window:
        w = np.hanning(len(y))
        y = y * w

    # FFT (one-sided)
    Y = np.fft.rfft(y)
    mtf = np.abs(Y)
    # Normalize to 1 at zero frequency
    if mtf[0] == 0:
        # in practice should not happen; add epsilon
        mtf[0] = 1e-12
    mtf = mtf / mtf[0]

    # Frequency axis in cycles/pixel along u (bin spacing = 1/oversample pixel)
    du = np.median(np.diff(uc))  # in pixels (since uc built in pixel units)
    # du should be ~ 1/oversample
    freq_cyc_per_pixel = np.fft.rfftfreq(len(y), d=du)

    # Convert to cycles/mm
    pixel_size_mm = pixel_size_um * 1e-3
    freq_cyc_per_mm = freq_cyc_per_pixel / pixel_size_mm

    # MTF50
    mtf50_idx = np.argmin(np.abs(mtf - 0.5))
    mtf50_cyc_per_mm = freq_cyc_per_mm[mtf50_idx]

    return freq_cyc_per_mm, mtf, mtf50_cyc_per_mm

def run_mtf_pipeline(img: np.ndarray, cfg: Config):
    """Full pipeline: estimate edge → ESF → LSF → MTF → plots"""
    # Optionally ROI
    if cfg.roi is not None:
        y0, y1, x0, x1 = cfg.roi
        img = img[y0:y1, x0:x1]

    theta, c = estimate_edge_line_least_squares(img)
    uc, esf = extract_esf(img, theta, c, oversample=cfg.oversample)
    uc, lsf = compute_lsf_from_esf(uc, esf, cfg.lsmooth_window, cfg.lsmooth_poly)
    freq_mm, mtf, mtf50 = compute_mtf_from_lsf(uc, lsf, apply_window=cfg.apply_window,
                                               oversample=cfg.oversample, pixel_size_um=cfg.pixel_size_um)

    # Plots
    fig, axes = plt.subplots(1, 3, figsize=(15,4))
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title("Edge image (ROI)")
    axes[0].axis('off')

    axes[1].plot(uc, esf, lw=1)
    axes[1].set_title("ESF (super-sampled)")
    axes[1].set_xlabel("Distance along normal (pixels)")
    axes[1].set_ylabel("Intensity (ADU)")

    pixel_size_mm = cfg.pixel_size_um * 1e-3
    nyq = 1.0 / (2.0 * pixel_size_mm)

    axes[2].plot(freq_mm, mtf, lw=1)
    axes[2].set_xlim(0, nyq)   # 🔑 나이퀴스트까지만 표시
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title(f"MTF (MTF50 ≈ {mtf50:.2f} cy/mm, Nyquist ≈ {nyq:.1f})")
    axes[2].set_xlabel("Spatial frequency (cycles/mm)")
    axes[2].set_ylabel("MTF")

    plt.tight_layout()
    plt.show()

    return {
        "theta_rad": theta,
        "c": c,
        "uc": uc,
        "esf": esf,
        "lsf": lsf,
        "freq_cyc_per_mm": freq_mm,
        "mtf": mtf,
        "mtf50_cyc_per_mm": mtf50
    }

# -----------------------------
# Main: choose real or synthetic
# -----------------------------
if __name__ == "__main__":
    use_synthetic = True
    IMAGE_PATH = "YOUR_EDGE_IMAGE.tif"  # put your real file path here

    if use_synthetic:
        img = generate_slanted_edge(
            shape=(512, 512),
            angle_deg=5.0,
            edge_gray_low=2000,
            edge_gray_high=12000,
            blur_sigma_px=1.8,
            noise_sigma_adu=100,
            seed=42
        )
    else:
        img = load_u16_grayscale(IMAGE_PATH)

    results = run_mtf_pipeline(img, CFG)

    # Print summary
    print(f"Estimated edge angle (deg): {np.rad2deg(results['theta_rad']):.2f}")
    print(f"MTF50 ≈ {results['mtf50_cyc_per_mm']:.2f} cycles/mm")