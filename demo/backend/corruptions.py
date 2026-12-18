"""Lightweight, deterministic severity-5 image corruptions using only NumPy and Pillow."""

from __future__ import annotations

import io
from typing import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def _clamp_u8(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0.0, 255.0).round().astype(np.uint8)


def _gaussian_noise(x_f: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return x_f + rng.normal(0.0, 0.38, size=x_f.shape).astype(np.float32)


def _shot_noise(x_f: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    c = 3.0
    return rng.poisson(np.clip(x_f, 0.0, 1.0) * c).astype(np.float32) / c


def _impulse_noise(x_f: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = x_f.copy()
    mask = rng.random(x_f.shape[:2])
    salt = mask < 0.125
    pepper = (mask >= 0.125) & (mask < 0.25)
    out[salt] = 1.0
    out[pepper] = 0.0
    return out


def _defocus_blur(pil: Image.Image, rng: np.random.Generator) -> Image.Image:
    return pil.filter(ImageFilter.GaussianBlur(radius=4.5))


def _glass_blur(pil: Image.Image, rng: np.random.Generator) -> Image.Image:
    blurred = pil.filter(ImageFilter.GaussianBlur(radius=2.2))
    arr = np.asarray(blurred, dtype=np.uint8)
    h, w, _ = arr.shape
    dy = rng.integers(-4, 5, size=(h, w))
    dx = rng.integers(-4, 5, size=(h, w))
    yy = np.clip(np.arange(h)[:, None] + dy, 0, h - 1)
    xx = np.clip(np.arange(w)[None, :] + dx, 0, w - 1)
    displaced = arr[yy, xx]
    return Image.fromarray(displaced, mode="RGB").filter(ImageFilter.GaussianBlur(radius=1.5))


def _motion_blur(pil: Image.Image, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(pil, dtype=np.float32)
    h, w, _ = arr.shape
    angle = float(rng.uniform(-45.0, 45.0))
    rad = np.deg2rad(angle)
    dx_step, dy_step = np.cos(rad), np.sin(rad)
    n_steps = 15
    acc = np.zeros_like(arr)
    offsets = np.linspace(-n_steps / 2.0, n_steps / 2.0, n_steps)
    for d in offsets:
        sx = int(round(d * dx_step))
        sy = int(round(d * dy_step))
        shifted = np.roll(arr, shift=(sy, sx), axis=(0, 1))
        acc += shifted
    return Image.fromarray(_clamp_u8(acc / n_steps), mode="RGB")


def _zoom_blur(pil: Image.Image, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(pil, dtype=np.float32)
    h, w, _ = arr.shape
    acc = arr.copy()
    factors = (1.05, 1.10, 1.15, 1.20, 1.25, 1.30)
    for zf in factors:
        zw, zh = int(round(w * zf)), int(round(h * zf))
        zoomed = pil.resize((zw, zh), Image.BILINEAR)
        x0, y0 = (zw - w) // 2, (zh - h) // 2
        crop = zoomed.crop((x0, y0, x0 + w, y0 + h))
        acc += np.asarray(crop, dtype=np.float32)
    return Image.fromarray(_clamp_u8(acc / (len(factors) + 1)), mode="RGB")


def _snow(pil: Image.Image, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    snow_raw = rng.normal(0.55, 0.32, size=(h, w)).astype(np.float32)
    snow_mask = np.where(snow_raw > 0.78, snow_raw, 0.0)
    snow_img = Image.fromarray(_clamp_u8(snow_mask * 255.0), mode="L").filter(
        ImageFilter.GaussianBlur(radius=1.5)
    )
    snow_layer = np.asarray(snow_img, dtype=np.float32)[..., None] / 255.0
    gray = arr.mean(axis=2, keepdims=True)
    out = np.clip(0.8 * arr + 0.2 * gray + snow_layer * 0.9, 0.0, 1.0)
    return Image.fromarray(_clamp_u8(out * 255.0), mode="RGB")


def _frost(pil: Image.Image, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    noise_small = rng.uniform(0.35, 0.90, size=(max(16, h // 4), max(16, w // 4))).astype(np.float32)
    frost_img = (
        Image.fromarray(_clamp_u8(noise_small * 255.0), mode="L")
        .resize((w, h), Image.BILINEAR)
        .filter(ImageFilter.GaussianBlur(radius=3.0))
    )
    frost_layer = np.asarray(frost_img, dtype=np.float32)[..., None] / 255.0
    out = np.clip(0.62 * arr + 0.52 * frost_layer, 0.0, 1.0)
    return Image.fromarray(_clamp_u8(out * 255.0), mode="RGB")


def _fog(pil: Image.Image, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    cloud = rng.uniform(0.25, 1.0, size=(max(8, h // 16), max(8, w // 16))).astype(np.float32)
    fog_img = (
        Image.fromarray(_clamp_u8(cloud * 255.0), mode="L")
        .resize((w, h), Image.BICUBIC)
        .filter(ImageFilter.GaussianBlur(radius=max(4.0, w / 24.0)))
    )
    fog_layer = np.asarray(fog_img, dtype=np.float32) / 255.0
    fmin, fmax = float(fog_layer.min()), float(fog_layer.max())
    if fmax > fmin:
        fog_layer = (fog_layer - fmin) / (fmax - fmin)
    out = np.clip(0.45 * arr + 0.55 * fog_layer[..., None], 0.0, 1.0)
    return Image.fromarray(_clamp_u8(out * 255.0), mode="RGB")


def _brightness(pil: Image.Image, rng: np.random.Generator) -> Image.Image:
    return ImageEnhance.Brightness(pil).enhance(1.85)


def _contrast(pil: Image.Image, rng: np.random.Generator) -> Image.Image:
    return ImageEnhance.Contrast(pil).enhance(0.22)


def _elastic_transform(pil: Image.Image, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(pil, dtype=np.uint8)
    h, w, _ = arr.shape
    gh, gw = max(8, h // 16), max(8, w // 16)
    dx_coarse = rng.uniform(-1.0, 1.0, size=(gh, gw)).astype(np.float32)
    dy_coarse = rng.uniform(-1.0, 1.0, size=(gh, gw)).astype(np.float32)

    dx_img = (
        Image.fromarray(_clamp_u8((dx_coarse + 1.0) * 127.5), mode="L")
        .resize((w, h), Image.BICUBIC)
        .filter(ImageFilter.GaussianBlur(radius=4.0))
    )
    dy_img = (
        Image.fromarray(_clamp_u8((dy_coarse + 1.0) * 127.5), mode="L")
        .resize((w, h), Image.BICUBIC)
        .filter(ImageFilter.GaussianBlur(radius=4.0))
    )
    amp = max(6.0, w * 0.07)
    dx = ((np.asarray(dx_img, dtype=np.float32) / 127.5) - 1.0) * amp
    dy = ((np.asarray(dy_img, dtype=np.float32) / 127.5) - 1.0) * amp

    yy = np.clip(np.round(np.arange(h)[:, None] + dy).astype(np.int64), 0, h - 1)
    xx = np.clip(np.round(np.arange(w)[None, :] + dx).astype(np.int64), 0, w - 1)
    return Image.fromarray(arr[yy, xx], mode="RGB")


def _pixelate(pil: Image.Image, rng: np.random.Generator) -> Image.Image:
    w, h = pil.size
    small = pil.resize((max(8, w // 6), max(8, h // 6)), Image.BILINEAR)
    return small.resize((w, h), Image.NEAREST)


def _jpeg_compression(pil: Image.Image, rng: np.random.Generator) -> Image.Image:
    w, h = pil.size
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=8)
    buf.seek(0)
    return Image.open(buf).convert("RGB").resize((w, h), Image.BILINEAR)


_FLOAT_CORRUPTIONS: dict[str, Callable[[np.ndarray, np.random.Generator], np.ndarray]] = {
    "gaussian_noise": _gaussian_noise,
    "shot_noise": _shot_noise,
    "impulse_noise": _impulse_noise,
}

_PIL_CORRUPTIONS: dict[str, Callable[[Image.Image, np.random.Generator], Image.Image]] = {
    "defocus_blur": _defocus_blur,
    "glass_blur": _glass_blur,
    "motion_blur": _motion_blur,
    "zoom_blur": _zoom_blur,
    "snow": _snow,
    "frost": _frost,
    "fog": _fog,
    "brightness": _brightness,
    "contrast": _contrast,
    "elastic_transform": _elastic_transform,
    "pixelate": _pixelate,
    "jpeg_compression": _jpeg_compression,
}


def apply_corruption(
    img_rgb_uint8: np.ndarray,
    corruption: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply a severity-5 synthetic corruption to an HWC RGB uint8 image."""
    if corruption in _FLOAT_CORRUPTIONS:
        x_f = img_rgb_uint8.astype(np.float32) / 255.0
        out = _FLOAT_CORRUPTIONS[corruption](x_f, rng)
        return _clamp_u8(np.clip(out, 0.0, 1.0) * 255.0)

    if corruption in _PIL_CORRUPTIONS:
        pil = Image.fromarray(img_rgb_uint8.astype(np.uint8), mode="RGB")
        corrupted = _PIL_CORRUPTIONS[corruption](pil, rng).convert("RGB")
        return np.asarray(corrupted, dtype=np.uint8)

    raise ValueError(f"Unsupported corruption '{corruption}'.")
