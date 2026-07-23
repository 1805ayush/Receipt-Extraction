from __future__ import annotations

import random

from PIL import Image, ImageFilter, ImageEnhance, ImageOps
import numpy as np

def degrade(img: Image.Image, rng: random.Random, difficulty: int) -> Image.Image:
    if difficulty <= 0:
        return img

    img = img.convert("RGB")
    scale = difficulty / 3.0  # 0.33, 0.66, 1.0

    # 1. Slight rotation / skew (phone photo angle)
    if rng.random() < 0.9:
        angle = rng.uniform(-4, 4) * (0.5 + scale)
        img = img.rotate(
            angle, resample=Image.BICUBIC, expand=True, fillcolor=(255, 255, 255)
        )

    # 2. Perspective warp at higher difficulty
    if difficulty >= 2 and rng.random() < 0.7:
        img = _perspective(img, rng, strength=0.04 * scale)

    # 3. Fade / low contrast (worn thermal paper)
    if rng.random() < 0.85:
        img = ImageEnhance.Contrast(img).enhance(1.0 - 0.45 * scale * rng.random())
        img = ImageEnhance.Brightness(img).enhance(1.0 + rng.uniform(-0.15, 0.20) * scale)

    # 4. Blur (out of focus)
    if rng.random() < 0.7:
        radius = rng.uniform(0.3, 1.8) * scale
        if radius > 0.15:
            img = img.filter(ImageFilter.GaussianBlur(radius))

    # 5. Sensor / paper noise
    if rng.random() < 0.9:
        img = _add_noise(img, sigma=rng.uniform(4, 22) * scale)

    # 6. Salt-and-pepper specks (thermal paper defects)
    if difficulty >= 2 and rng.random() < 0.6:
        img = _speckle(img, rng, amount=0.01 * scale)

    # 7. JPEG-style block artifacts via aggressive downscale+upscale
    if difficulty >= 2 and rng.random() < 0.6:
        w, h = img.size
        f = rng.uniform(0.55, 0.8)
        img = img.resize((max(1, int(w * f)), max(1, int(h * f))), Image.BILINEAR)
        img = img.resize((w, h), Image.BILINEAR)

    # 8. Uneven lighting gradient
    if difficulty >= 1 and rng.random() < 0.5:
        img = _lighting_gradient(img, rng, strength=0.35 * scale)

    return img

def _add_noise(img: Image.Image, sigma: float) -> Image.Image:
    arr = np.asarray(img).astype(np.float32)
    noise = np.random.normal(0, sigma, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def _speckle(img: Image.Image, rng: random.Random, amount: float) -> Image.Image:
    arr = np.asarray(img).copy()
    h, w = arr.shape[:2]
    n = int(h * w * amount)
    for _ in range(n):
        y, x = rng.randint(0, h - 1), rng.randint(0, w - 1)
        arr[y, x] = 0 if rng.random() < 0.5 else 255
    return Image.fromarray(arr)

def _lighting_gradient(img: Image.Image, rng: random.Random, strength: float) -> Image.Image:
    arr = np.asarray(img).astype(np.float32)
    h, w = arr.shape[:2]
    axis = rng.random() < 0.5
    grad = np.linspace(1 - strength, 1 + strength, w if axis else h)
    if axis:
        grad = np.tile(grad, (h, 1))
    else:
        grad = np.tile(grad.reshape(-1, 1), (1, w))
    arr *= grad[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

def _perspective(img: Image.Image, rng: random.Random, strength: float) -> Image.Image:
    w, h = img.size
    dx, dy = w * strength, h * strength
    def r(a):
        return rng.uniform(-a, a)
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    dst = [
        (r(dx), r(dy)), (w + r(dx), r(dy)),
        (w + r(dx), h + r(dy)), (r(dx), h + r(dy)),
    ]
    coeffs = _perspective_coeffs(dst, src)
    return img.transform(
        (w, h), Image.PERSPECTIVE, coeffs, Image.BICUBIC, fillcolor=(255, 255, 255)
    )


def _perspective_coeffs(src, dst):
    matrix = []
    for (sx, sy), (dx, dy) in zip(src, dst):
        matrix.append([dx, dy, 1, 0, 0, 0, -sx * dx, -sx * dy])
        matrix.append([0, 0, 0, dx, dy, 1, -sy * dx, -sy * dy])
    A = np.array(matrix, dtype=np.float64)
    B = np.array([c for p in src for c in p], dtype=np.float64)
    res = np.linalg.solve(A, B)
    return res.tolist()