"""
Modul Pra-pemrosesan Citra (`ImageProcessor`).
Bertanggung jawab membaca byte gambar dari unggahan berkas maupun kamera Streamlit,
memperbaiki rotasi EXIF, menyeragamkan kanal RGB, dan membentuk tensor float32.
"""

import io
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps


class ImageProcessor:
    """Memvalidasi dan mengubah citra mentah menjadi tensor input model Keras."""

    def __init__(self, target_size: int = 192):
        self.target_size: int = int(target_size)

    def set_target_size(self, new_size: int) -> None:
        """Menyesuaikan resolusi target secara dinamis sesuai input_shape model .keras."""
        if new_size and int(new_size) > 0:
            self.target_size = int(new_size)

    def decode_to_pil(self, raw_bytes: bytes) -> Image.Image:
        """Memvalidasi byte berkas dan mengembalikan objek PIL Image berorientasi benar."""
        if not raw_bytes:
            raise ValueError("Data citra kosong.")
        try:
            pil_img = Image.open(io.BytesIO(raw_bytes))
            pil_img.load()
        except Exception as exc:
            raise ValueError(f"Berkas bukan format gambar yang valid atau rusak: {exc}") from exc

        return ImageOps.exif_transpose(pil_img).convert("RGB")

    def prepare_tensor(self, raw_bytes: bytes) -> Tuple[np.ndarray, Image.Image, str]:
        """
        Mengonversi byte citra menjadi batch tensor (1, H, W, 3) float32 [0.0, 255.0],
        mengembalikan (tensor, pil_rgb_preview, string_resolusi_asli).
        """
        rgb_img = self.decode_to_pil(raw_bytes)
        orig_w, orig_h = rgb_img.size
        resized = rgb_img.resize(
            (self.target_size, self.target_size),
            Image.Resampling.BILINEAR,
        )
        arr = np.asarray(resized, dtype=np.float32)
        batch_tensor = np.expand_dims(arr, axis=0)
        return batch_tensor, rgb_img, f"{orig_w}x{orig_h}"
