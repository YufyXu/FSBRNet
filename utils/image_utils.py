import os
import random
import numpy as np
from PIL import Image


def crop_img(image: np.ndarray, base: int = 16) -> np.ndarray:
    """Center-crop an HxWxC numpy image so its spatial dimensions are multiples of `base`."""
    h, w = image.shape[0], image.shape[1]
    crop_h = h % base
    crop_w = w % base
    return image[crop_h // 2 : h - crop_h + crop_h // 2, crop_w // 2 : w - crop_w + crop_w // 2, :]


def data_augmentation(image: np.ndarray, mode: int) -> np.ndarray:
    """Apply one of 8 dihedral flip/rotation transforms."""
    if mode == 0:
        return image
    elif mode == 1:
        return np.flipud(image)
    elif mode == 2:
        return np.rot90(image)
    elif mode == 3:
        return np.flipud(np.rot90(image))
    elif mode == 4:
        return np.rot90(image, k=2)
    elif mode == 5:
        return np.flipud(np.rot90(image, k=2))
    elif mode == 6:
        return np.rot90(image, k=3)
    elif mode == 7:
        return np.flipud(np.rot90(image, k=3))
    else:
        raise ValueError(f"Invalid augmentation mode: {mode}")


def random_augmentation(*arrays):
    """Apply the same random dihedral augmentation to all input arrays."""
    flag_aug = random.randint(0, 7)
    return [data_augmentation(arr, flag_aug).copy() for arr in arrays]


def save_rgb_image(img_np: np.ndarray, out_path: str) -> None:
    """Save a float32 HxWx3 image in [0, 1] to disk as PNG/JPEG."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    arr = np.clip(img_np * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(out_path)
