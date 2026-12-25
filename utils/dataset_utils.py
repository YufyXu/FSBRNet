import os
import random
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import Compose, RandomCrop, ToPILImage, ToTensor

from utils.degradation_utils import GaussianDegradation
from utils.image_utils import crop_img, random_augmentation


def _safe_paired_crop(img_1: np.ndarray, img_2: np.ndarray, patch_size: int):
    """Randomly crop a paired patch, reflect-padding if either dimension is smaller than patch_size."""
    h, w = img_1.shape[0], img_1.shape[1]
    if h < patch_size or w < patch_size:
        pad_h = max(0, patch_size - h)
        pad_w = max(0, patch_size - w)
        img_1 = np.pad(img_1, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        img_2 = np.pad(img_2, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        h, w = img_1.shape[0], img_1.shape[1]
    ind_h = random.randint(0, h - patch_size)
    ind_w = random.randint(0, w - patch_size)
    patch_1 = img_1[ind_h : ind_h + patch_size, ind_w : ind_w + patch_size]
    patch_2 = img_2[ind_h : ind_h + patch_size, ind_w : ind_w + patch_size]
    return patch_1, patch_2


class AllInOneTrainDataset3D(Dataset):
    """
    Joint three-degradation training dataset:
      - Gaussian denoising (BSD400 + WED, sigma in {15, 25, 50}, 3x repeat per level)
      - Deraining (Rain100L, 120x repeat)
      - Outdoor dehazing (RESIDE-OTS)
    """

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.degrader = GaussianDegradation()
        self.de_type = list(args.de_type)
        self.crop_transform = Compose([ToPILImage(), RandomCrop(args.patch_size)])
        self.to_tensor = ToTensor()
        self._init_ids()
        self._merge_ids()

    def _init_ids(self):
        if any(t in self.de_type for t in ("denoise_15", "denoise_25", "denoise_50")):
            self._init_clean_ids()
        if "derain" in self.de_type:
            self._init_rain_ids()
        if "dehaze" in self.de_type:
            self._init_haze_ids()

    def _init_clean_ids(self):
        ref_file = os.path.join(self.args.data_file_dir, "noisy", "denoise.txt")
        with open(ref_file, "r", encoding="utf-8") as f:
            ref_names = {line.strip() for line in f if line.strip()}
        name_list = sorted(os.listdir(self.args.denoise_dir))
        clean_ids = [
            os.path.join(self.args.denoise_dir, name)
            for name in name_list
            if name.strip() in ref_names
        ]
        if "denoise_15" in self.de_type:
            self.s15_ids = [{"clean_id": x, "de_type": 0} for x in clean_ids] * 3
        if "denoise_25" in self.de_type:
            self.s25_ids = [{"clean_id": x, "de_type": 1} for x in clean_ids] * 3
        if "denoise_50" in self.de_type:
            self.s50_ids = [{"clean_id": x, "de_type": 2} for x in clean_ids] * 3
        print(f"Total Denoise Clean Images: {len(clean_ids)}")

    def _init_rain_ids(self):
        ref_file = os.path.join(self.args.data_file_dir, "rainy", "rainTrain.txt")
        with open(ref_file, "r", encoding="utf-8") as f:
            ids = [os.path.join(self.args.derain_dir, line.strip()) for line in f if line.strip()]
        self.rain_ids = [{"clean_id": x, "de_type": 3} for x in ids] * 120
        print(f"Total Derain Samples (120x): {len(self.rain_ids)}")

    def _init_haze_ids(self):
        ref_file = os.path.join(self.args.data_file_dir, "hazy", "hazy_outside.txt")
        with open(ref_file, "r", encoding="utf-8") as f:
            ids = [os.path.join(self.args.dehaze_dir, line.strip()) for line in f if line.strip()]
        self.haze_ids = [{"clean_id": x, "de_type": 4} for x in ids]
        print(f"Total Dehaze Samples: {len(self.haze_ids)}")

    def _merge_ids(self):
        self.sample_ids = []
        if "denoise_15" in self.de_type:
            self.sample_ids += self.s15_ids
        if "denoise_25" in self.de_type:
            self.sample_ids += self.s25_ids
        if "denoise_50" in self.de_type:
            self.sample_ids += self.s50_ids
        if "derain" in self.de_type:
            self.sample_ids += self.rain_ids
        if "dehaze" in self.de_type:
            self.sample_ids += self.haze_ids
        print(f"Total 3D Training Samples per Epoch: {len(self.sample_ids)}")

    @staticmethod
    def _get_rain_gt(rainy_path: str) -> str:
        norm = rainy_path.replace("\\", "/")
        return norm.split("rainy")[0] + "gt/norain-" + norm.split("rain-")[-1]

    @staticmethod
    def _get_haze_gt(hazy_path: str) -> str:
        norm = hazy_path.replace("\\", "/")
        dir_name = norm.split("synthetic")[0] + "original/"
        name = norm.split("/")[-1].split("_")[0]
        suffix = "." + norm.split(".")[-1]
        return dir_name + name + suffix

    def __getitem__(self, idx: int):
        sample = self.sample_ids[idx]
        de_id = sample["de_type"]

        if de_id < 3:
            clean_path = sample["clean_id"]
            clean_img = crop_img(np.array(Image.open(clean_path).convert("RGB")), base=16)
            h, w = clean_img.shape[:2]
            if h < self.args.patch_size or w < self.args.patch_size:
                clean_img = np.pad(
                    clean_img,
                    ((0, max(0, self.args.patch_size - h)), (0, max(0, self.args.patch_size - w)), (0, 0)),
                    mode="reflect",
                )
            clean_patch = np.array(self.crop_transform(clean_img))
            clean_patch = random_augmentation(clean_patch)[0]
            degrad_patch = self.degrader.single_degrade(clean_patch, de_id)
            clean_name = os.path.splitext(os.path.basename(clean_path))[0]
        else:
            degrad_img = crop_img(np.array(Image.open(sample["clean_id"]).convert("RGB")), base=16)
            clean_path = self._get_rain_gt(sample["clean_id"]) if de_id == 3 else self._get_haze_gt(sample["clean_id"])
            clean_img = crop_img(np.array(Image.open(clean_path).convert("RGB")), base=16)
            degrad_patch, clean_patch = random_augmentation(
                *_safe_paired_crop(degrad_img, clean_img, self.args.patch_size)
            )
            clean_name = os.path.splitext(os.path.basename(clean_path))[0]

        return [clean_name, de_id], self.to_tensor(degrad_patch), self.to_tensor(clean_patch)

    def __len__(self) -> int:
        return len(self.sample_ids)


class AllInOneTrainDataset5D(Dataset):
    """
    Joint five-degradation training dataset:
      - Gaussian denoising (BSD400 + WED, sigma in {15, 25, 50}, 3x repeat per level)
      - Deraining (Rain100L, 80x repeat)
      - Outdoor dehazing (RESIDE-OTS)
      - Motion deblurring (GoPro, 30x repeat)
      - Low-light enhancement (LOL-v1, 60x repeat)
    """

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.degrader = GaussianDegradation()
        self.de_type = list(args.de_type)
        self.crop_transform = Compose([ToPILImage(), RandomCrop(args.patch_size)])
        self.to_tensor = ToTensor()
        self._init_ids()
        self._merge_ids()

    def _init_ids(self):
        if any(t in self.de_type for t in ("denoise_15", "denoise_25", "denoise_50")):
            self._init_clean_ids()
        if "derain" in self.de_type:
            self._init_rain_ids()
        if "dehaze" in self.de_type:
            self._init_haze_ids()
        if "deblur" in self.de_type:
            self._init_blur_ids()
        if "lowlight" in self.de_type:
            self._init_lol_ids()

    def _init_clean_ids(self):
        ref_file = os.path.join(self.args.data_file_dir, "noisy", "denoise.txt")
        with open(ref_file, "r", encoding="utf-8") as f:
            ref_names = {line.strip() for line in f if line.strip()}
        name_list = sorted(os.listdir(self.args.denoise_dir))
        clean_ids = [
            os.path.join(self.args.denoise_dir, name)
            for name in name_list
            if name.strip() in ref_names
        ]
        if "denoise_15" in self.de_type:
            self.s15_ids = [{"clean_id": x, "de_type": 0} for x in clean_ids] * 3
        if "denoise_25" in self.de_type:
            self.s25_ids = [{"clean_id": x, "de_type": 1} for x in clean_ids] * 3
        if "denoise_50" in self.de_type:
            self.s50_ids = [{"clean_id": x, "de_type": 2} for x in clean_ids] * 3
        print(f"Total Denoise Clean Images: {len(clean_ids)}")

    def _init_rain_ids(self):
        ref_file = os.path.join(self.args.data_file_dir, "rainy", "rainTrain.txt")
        with open(ref_file, "r", encoding="utf-8") as f:
            ids = [os.path.join(self.args.derain_dir, line.strip()) for line in f if line.strip()]
        self.rain_ids = [{"clean_id": x, "de_type": 3} for x in ids] * 80
        print(f"Total Derain Samples (80x): {len(self.rain_ids)}")

    def _init_haze_ids(self):
        ref_file = os.path.join(self.args.data_file_dir, "hazy", "hazy_outside.txt")
        with open(ref_file, "r", encoding="utf-8") as f:
            ids = [os.path.join(self.args.dehaze_dir, line.strip()) for line in f if line.strip()]
        self.haze_ids = [{"clean_id": x, "de_type": 4} for x in ids]
        print(f"Total Dehaze Samples: {len(self.haze_ids)}")

    def _init_blur_ids(self):
        ref_file = os.path.join(self.args.data_file_dir, "gopro", "train_gopro.txt")
        with open(ref_file, "r", encoding="utf-8") as f:
            ids = [os.path.join(self.args.deblur_dir, "blur", line.strip()) for line in f if line.strip()]
        self.blur_ids = [{"clean_id": x, "de_type": 5} for x in ids] * 30
        print(f"Total Deblur Samples (30x): {len(self.blur_ids)}")

    def _init_lol_ids(self):
        ref_file = os.path.join(self.args.data_file_dir, "lol", "train_lol.txt")
        with open(ref_file, "r", encoding="utf-8") as f:
            ids = [os.path.join(self.args.lowlight_dir, "low", line.strip()) for line in f if line.strip()]
        self.lol_ids = [{"clean_id": x, "de_type": 6} for x in ids] * 60
        print(f"Total Low-Light Samples (60x): {len(self.lol_ids)}")

    def _merge_ids(self):
        self.sample_ids = []
        if "denoise_15" in self.de_type:
            self.sample_ids += self.s15_ids
        if "denoise_25" in self.de_type:
            self.sample_ids += self.s25_ids
        if "denoise_50" in self.de_type:
            self.sample_ids += self.s50_ids
        if "derain" in self.de_type:
            self.sample_ids += self.rain_ids
        if "dehaze" in self.de_type:
            self.sample_ids += self.haze_ids
        if "deblur" in self.de_type:
            self.sample_ids += self.blur_ids
        if "lowlight" in self.de_type:
            self.sample_ids += self.lol_ids
        print(f"Total 5D Training Samples per Epoch: {len(self.sample_ids)}")

    @staticmethod
    def _get_rain_gt(rainy_path: str) -> str:
        norm = rainy_path.replace("\\", "/")
        return norm.split("rainy")[0] + "gt/norain-" + norm.split("rain-")[-1]

    @staticmethod
    def _get_haze_gt(hazy_path: str) -> str:
        norm = hazy_path.replace("\\", "/")
        dir_name = norm.split("synthetic")[0] + "original/"
        name = norm.split("/")[-1].split("_")[0]
        suffix = "." + norm.split(".")[-1]
        return dir_name + name + suffix

    @staticmethod
    def _get_blur_gt(blur_path: str) -> str:
        norm = blur_path.replace("\\", "/")
        return norm.split("/blur")[0] + "/sharp/" + norm.split("/")[-1]

    @staticmethod
    def _get_lol_gt(lol_path: str) -> str:
        norm = lol_path.replace("\\", "/")
        return norm.split("/low")[0] + "/high/" + norm.split("/")[-1]

    def __getitem__(self, idx: int):
        sample = self.sample_ids[idx]
        de_id = sample["de_type"]

        if de_id < 3:
            clean_path = sample["clean_id"]
            clean_img = crop_img(np.array(Image.open(clean_path).convert("RGB")), base=16)
            h, w = clean_img.shape[:2]
            if h < self.args.patch_size or w < self.args.patch_size:
                clean_img = np.pad(
                    clean_img,
                    ((0, max(0, self.args.patch_size - h)), (0, max(0, self.args.patch_size - w)), (0, 0)),
                    mode="reflect",
                )
            clean_patch = np.array(self.crop_transform(clean_img))
            clean_patch = random_augmentation(clean_patch)[0]
            degrad_patch = self.degrader.single_degrade(clean_patch, de_id)
            clean_name = os.path.splitext(os.path.basename(clean_path))[0]
        else:
            degrad_img = crop_img(np.array(Image.open(sample["clean_id"]).convert("RGB")), base=16)
            if de_id == 3:
                clean_path = self._get_rain_gt(sample["clean_id"])
            elif de_id == 4:
                clean_path = self._get_haze_gt(sample["clean_id"])
            elif de_id == 5:
                clean_path = self._get_blur_gt(sample["clean_id"])
            else:
                clean_path = self._get_lol_gt(sample["clean_id"])
            clean_img = crop_img(np.array(Image.open(clean_path).convert("RGB")), base=16)
            degrad_patch, clean_patch = random_augmentation(
                *_safe_paired_crop(degrad_img, clean_img, self.args.patch_size)
            )
            clean_name = os.path.splitext(os.path.basename(clean_path))[0]

        return [clean_name, de_id], self.to_tensor(degrad_patch), self.to_tensor(clean_patch)

    def __len__(self) -> int:
        return len(self.sample_ids)


class DenoiseTestDataset(Dataset):
    """Gaussian denoising evaluation dataset with deterministic per-sigma seeding."""

    IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")

    def __init__(self, denoise_path: str, sigma: float = 25.0, seed: int = 42):
        super().__init__()
        self.clean_ids = sorted(
            os.path.join(denoise_path, f)
            for f in os.listdir(denoise_path)
            if f.lower().endswith(self.IMG_EXTS)
        )
        self.sigma = float(sigma)
        self.seed = int(seed)
        self.to_tensor = ToTensor()

    def set_sigma(self, sigma: float):
        self.sigma = float(sigma)

    def __getitem__(self, idx: int):
        path = self.clean_ids[idx]
        clean_img = crop_img(np.array(Image.open(path).convert("RGB")), base=16)
        rng = np.random.RandomState(self.seed + int(self.sigma) * 1000 + idx)
        noise = rng.randn(*clean_img.shape)
        noisy_img = np.clip(clean_img + noise * self.sigma, 0, 255).astype(np.uint8)
        name = os.path.splitext(os.path.basename(path))[0]
        return [name], self.to_tensor(noisy_img), self.to_tensor(clean_img)

    def __len__(self) -> int:
        return len(self.clean_ids)


class DerainDehazeDataset(Dataset):
    """Evaluation dataset for paired deraining or dehazing directories."""

    IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")

    def __init__(self, root_dir: str, task: str = "derain"):
        super().__init__()
        self.task = task
        self.to_tensor = ToTensor()
        in_dir = os.path.join(root_dir, "input")
        self.ids = sorted(
            os.path.join(in_dir, f)
            for f in os.listdir(in_dir)
            if f.lower().endswith(self.IMG_EXTS)
        )

    def _get_gt_path(self, degraded_path: str) -> str:
        norm = degraded_path.replace("\\", "/")
        if self.task == "derain":
            return norm.replace("/input/", "/target/")
        base = norm.split("/input/")[0] + "/target/"
        stem = os.path.basename(norm).split("_")[0]
        for ext in (".png", ".jpg", ".jpeg"):
            cand = base + stem + ext
            if os.path.exists(cand):
                return cand
        return base + stem + ".png"

    def __getitem__(self, idx: int):
        deg_path = self.ids[idx]
        gt_path = self._get_gt_path(deg_path)
        deg = crop_img(np.array(Image.open(deg_path).convert("RGB")), base=16)
        gt = crop_img(np.array(Image.open(gt_path).convert("RGB")), base=16)
        name = os.path.splitext(os.path.basename(deg_path))[0]
        return [name], self.to_tensor(deg), self.to_tensor(gt)

    def __len__(self) -> int:
        return len(self.ids)


class DeblurTestDataset(Dataset):
    """Evaluation dataset for GoPro motion deblurring."""

    IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")

    def __init__(self, deblur_path: str):
        super().__init__()
        blur_dir = os.path.join(deblur_path, "blur")
        self.sharp_dir = os.path.join(deblur_path, "sharp")
        self.ids = sorted(
            os.path.join(blur_dir, f)
            for f in os.listdir(blur_dir)
            if f.lower().endswith(self.IMG_EXTS)
        )
        self.to_tensor = ToTensor()

    def __getitem__(self, idx: int):
        deg_path = self.ids[idx]
        gt_path = os.path.join(self.sharp_dir, os.path.basename(deg_path))
        deg = crop_img(np.array(Image.open(deg_path).convert("RGB")), base=16)
        gt = crop_img(np.array(Image.open(gt_path).convert("RGB")), base=16)
        name = os.path.splitext(os.path.basename(deg_path))[0]
        return [name], self.to_tensor(deg), self.to_tensor(gt)

    def __len__(self) -> int:
        return len(self.ids)


class LOLTestDataset(Dataset):
    """Evaluation dataset for LOL-v1 low-light enhancement."""

    IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")

    def __init__(self, lowlight_path: str):
        super().__init__()
        low_dir = os.path.join(lowlight_path, "low")
        self.high_dir = os.path.join(lowlight_path, "high")
        self.ids = sorted(
            os.path.join(low_dir, f)
            for f in os.listdir(low_dir)
            if f.lower().endswith(self.IMG_EXTS)
        )
        self.to_tensor = ToTensor()

    def __getitem__(self, idx: int):
        deg_path = self.ids[idx]
        gt_path = os.path.join(self.high_dir, os.path.basename(deg_path))
        deg = crop_img(np.array(Image.open(deg_path).convert("RGB")), base=16)
        gt = crop_img(np.array(Image.open(gt_path).convert("RGB")), base=16)
        name = os.path.splitext(os.path.basename(deg_path))[0]
        return [name], self.to_tensor(deg), self.to_tensor(gt)

    def __len__(self) -> int:
        return len(self.ids)
