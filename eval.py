import argparse
import glob
import json
import os
import time

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch
from torch.utils.data import DataLoader

from models.fsbrnet import FSBRNet
from utils.dataset_utils import DenoiseTestDataset
from utils.image_utils import crop_img, save_rgb_image


def rgb_to_y(img: np.ndarray) -> np.ndarray:
    """Convert RGB float image in [0, 1] to YCbCr luminance channel in [0, 1]."""
    return (65.481 * img[..., 0] + 128.553 * img[..., 1] + 24.966 * img[..., 2] + 16.0) / 255.0


def center_match(deg: np.ndarray, gt: np.ndarray, base: int = 16):
    dh, dw = deg.shape[:2]
    gh, gw = gt.shape[:2]
    if (gh, gw) != (dh, dw):
        th, tw = min(dh, gh), min(dw, gw)
        y0, x0 = (gh - th) // 2, (gw - tw) // 2
        gt = gt[y0 : y0 + th, x0 : x0 + tw]
        y1, x1 = (dh - th) // 2, (dw - tw) // 2
        deg = deg[y1 : y1 + th, x1 : x1 + tw]
    return crop_img(deg, base=base), crop_img(gt, base=base)


def calc_metrics(out_np: np.ndarray, gt_np: np.ndarray):
    p = float(peak_signal_noise_ratio(gt_np, out_np, data_range=1.0))
    s = float(structural_similarity(gt_np, out_np, data_range=1.0, channel_axis=-1))
    return p, s


@torch.no_grad()
def infer_image(net, img_tensor: torch.Tensor, tile: int = None, overlap: int = 64, max_batch: int = 14):
    """
    FP32 blind inference. When `tile` is specified and image exceeds tile size,
    applies Hann-windowed overlapping tiles (used for high-resolution GoPro deblurring).
    """
    _, _, H, W = img_tensor.shape
    if tile is None or (H <= tile and W <= tile):
        return net(img_tensor).float().clamp(0.0, 1.0)

    stride = tile - overlap
    wy = torch.hann_window(tile, periodic=False, device=img_tensor.device).clamp(min=0.05)
    wx = torch.hann_window(tile, periodic=False, device=img_tensor.device).clamp(min=0.05)
    w2d = (wy[:, None] * wx[None, :]).view(1, 1, tile, tile)

    hs = list(range(0, max(1, H - tile + 1), stride))
    if hs[-1] + tile < H:
        hs.append(max(0, H - tile))
    ws = list(range(0, max(1, W - tile + 1), stride))
    if ws[-1] + tile < W:
        ws.append(max(0, W - tile))

    coords = [(hi, wi) for hi in hs for wi in ws]
    patches = torch.cat([img_tensor[:, :, hi : hi + tile, wi : wi + tile] for hi, wi in coords], dim=0)

    preds = []
    for i in range(0, len(coords), max_batch):
        preds.append(net(patches[i : i + max_batch]).float())
    preds = torch.cat(preds, dim=0)

    out_acc = torch.zeros_like(img_tensor, dtype=torch.float32)
    w_acc = torch.zeros((1, 1, H, W), dtype=torch.float32, device=img_tensor.device)
    for idx, (hi, wi) in enumerate(coords):
        out_acc[:, :, hi : hi + tile, wi : wi + tile] += preds[idx : idx + 1] * w2d
        w_acc[:, :, hi : hi + tile, wi : wi + tile] += w2d
    return (out_acc / w_acc.clamp(min=1e-6)).clamp(0.0, 1.0)


def load_model_from_ckpt(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_args = ckpt.get("args", {})

    enc_blks = tuple(int(x) for x in m_args.get("enc_blks", "2,2,4,18").split(","))
    dec_blks = tuple(int(x) for x in m_args.get("dec_blks", "2,2,2,2").split(","))
    num_atoms = m_args.get("num_atoms", 32)
    eff_topk = num_atoms if m_args.get("soft_bank", False) else m_args.get("topk", num_atoms)
    if "no_norm_res" in m_args:
        norm_res = not m_args["no_norm_res"]
    else:
        norm_res = m_args.get("norm_res", True)

    net = FSBRNet(
        width=m_args.get("width", 32),
        enc_blk_nums=enc_blks,
        dec_blk_nums=dec_blks,
        num_atoms=num_atoms,
        topk=eff_topk,
        rank=m_args.get("rank", 8),
        use_fsodb=(not m_args.get("no_fsodb", False)),
        use_rbsc=(not m_args.get("no_rbsc", False)),
        use_salr=(not m_args.get("no_salr", False)),
        norm_res=norm_res,
        max_scale=m_args.get("max_scale", 15.0),
    ).to(device).eval()

    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    net.load_state_dict(state_dict, strict=True)
    return net, ckpt


@torch.no_grad()
def eval_denoise(net, path: str, sigma: float, device: torch.device):
    if not os.path.isdir(path):
        return None
    ds = DenoiseTestDataset(path, sigma=sigma)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)
    ps, ss = [], []
    for _, deg, cln in loader:
        out = infer_image(net, deg.to(device))[0].permute(1, 2, 0).cpu().numpy()
        gt = cln[0].permute(1, 2, 0).numpy()
        p, s = calc_metrics(out, gt)
        ps.append(p)
        ss.append(s)
    return {"psnr": round(float(np.mean(ps)), 4), "ssim": round(float(np.mean(ss)), 4), "n": len(ps)}


@torch.no_grad()
def eval_rain100l(net, test_root: str, device: torch.device):
    rain_dir = os.path.join(test_root, "Derain", "Rain100L")
    files = sorted(glob.glob(os.path.join(rain_dir, "rainy", "rain-*.png")))
    if not files:
        files = sorted(glob.glob(os.path.join(rain_dir, "input", "*")))
    if not files:
        return None

    p_rgb, s_rgb, p_y, s_y = [], [], [], []
    for fp in files:
        base = os.path.basename(fp)
        if "rain-" in base and os.path.exists(os.path.join(rain_dir, "norain-" + base.split("rain-")[-1])):
            gt_fp = os.path.join(rain_dir, "norain-" + base.split("rain-")[-1])
        else:
            gt_fp = fp.replace(os.sep + "input" + os.sep, os.sep + "target" + os.sep)
        if not os.path.exists(gt_fp):
            continue
        deg = np.array(Image.open(fp).convert("RGB"))
        gt = np.array(Image.open(gt_fp).convert("RGB"))
        deg, gt = center_match(deg, gt)
        inp = torch.from_numpy(deg.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        out = infer_image(net, inp)[0].permute(1, 2, 0).cpu().numpy()
        gt_f = gt.astype(np.float32) / 255.0
        pr, sr = calc_metrics(out, gt_f)
        p_rgb.append(pr)
        s_rgb.append(sr)
        out_y, gt_y = rgb_to_y(out), rgb_to_y(gt_f)
        p_y.append(float(peak_signal_noise_ratio(gt_y, out_y, data_range=1.0)))
        s_y.append(float(structural_similarity(gt_y, out_y, data_range=1.0)))
    return {
        "psnr_y": round(float(np.mean(p_y)), 4),
        "ssim_y": round(float(np.mean(s_y)), 4),
        "psnr_rgb": round(float(np.mean(p_rgb)), 4),
        "ssim_rgb": round(float(np.mean(s_rgb)), 4),
        "n": len(p_y),
    }


@torch.no_grad()
def eval_sots(net, test_root: str, device: torch.device, split: str = "outdoor"):
    base_dir = os.path.join(test_root, "Dehaze", "SOTS", split)
    hazy_dir = os.path.join(base_dir, "hazy")
    gt_dir = os.path.join(base_dir, "gt")
    if not os.path.isdir(hazy_dir):
        hazy_dir = os.path.join(base_dir, "input")
        gt_dir = os.path.join(base_dir, "target")
    if not os.path.isdir(hazy_dir):
        return None
    files = sorted(glob.glob(os.path.join(hazy_dir, "*")))
    ps, ss = [], []
    for fp in files:
        stem = os.path.basename(fp).split("_")[0]
        cands = glob.glob(os.path.join(gt_dir, stem + ".*"))
        if not cands:
            continue
        deg = np.array(Image.open(fp).convert("RGB"))
        gt = np.array(Image.open(cands[0]).convert("RGB"))
        deg, gt = center_match(deg, gt)
        inp = torch.from_numpy(deg.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        out = infer_image(net, inp)[0].permute(1, 2, 0).cpu().numpy()
        gt_f = gt.astype(np.float32) / 255.0
        p, s = calc_metrics(out, gt_f)
        ps.append(p)
        ss.append(s)
    return {"psnr": round(float(np.mean(ps)), 4), "ssim": round(float(np.mean(ss)), 4), "n": len(ps)}


@torch.no_grad()
def eval_paired_dir(net, deg_dir: str, gt_dir: str, device: torch.device, tile: int = None, overlap: int = 64):
    if not (os.path.isdir(deg_dir) and os.path.isdir(gt_dir)):
        return None
    files = sorted(
        f for f in glob.glob(os.path.join(deg_dir, "*")) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
    )
    ps, ss = [], []
    for fp in files:
        gt_fp = os.path.join(gt_dir, os.path.basename(fp))
        if not os.path.exists(gt_fp):
            continue
        deg = np.array(Image.open(fp).convert("RGB"))
        gt = np.array(Image.open(gt_fp).convert("RGB"))
        deg, gt = center_match(deg, gt)
        inp = torch.from_numpy(deg.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        out = infer_image(net, inp, tile=tile, overlap=overlap)[0].permute(1, 2, 0).cpu().numpy()
        gt_f = gt.astype(np.float32) / 255.0
        p, s = calc_metrics(out, gt_f)
        ps.append(p)
        ss.append(s)
    return {"psnr": round(float(np.mean(ps)), 4), "ssim": round(float(np.mean(ss)), 4), "n": len(ps)}


@torch.no_grad()
def restore_folder(net, input_dir: str, output_dir: str, device: torch.device, tile: int = None, overlap: int = 64):
    os.makedirs(output_dir, exist_ok=True)
    files = sorted(
        f for f in glob.glob(os.path.join(input_dir, "*")) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
    )
    for fp in files:
        img = np.array(Image.open(fp).convert("RGB"), dtype=np.float32) / 255.0
        inp = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)
        out = infer_image(net, inp, tile=tile, overlap=overlap)[0].permute(1, 2, 0).cpu().numpy()
        save_rgb_image(out, os.path.join(output_dir, os.path.basename(fp)))
    print(f"Restored {len(files)} images -> {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="FSBRNet Evaluation & Blind Inference")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to FSBRNet checkpoint (.ckpt / .pth)")
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "3D", "5D"])
    parser.add_argument("--data_root", type=str, default="./data", help="Dataset root containing Test/")
    parser.add_argument("--gopro_tile", type=int, default=256, help="Tile size for GoPro (0 = full-frame)")
    parser.add_argument("--gopro_overlap", type=int, default=64, help="Tile overlap for Hann-windowed GoPro inference")
    parser.add_argument("--out_json", type=str, default="", help="Optional path to save JSON metrics")
    parser.add_argument("--input_dir", type=str, default="", help="Optional folder for standalone blind restoration")
    parser.add_argument("--output_dir", type=str, default="./results", help="Output folder when --input_dir is set")
    parser.add_argument("--tile", type=int, default=0, help="Tile size for standalone folder inference (0 = full-frame)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, ckpt = load_model_from_ckpt(args.ckpt, device)
    params_m = sum(p.numel() for p in net.parameters()) / 1e6

    if args.input_dir:
        tile = args.tile if args.tile > 0 else None
        restore_folder(net, args.input_dir, args.output_dir, device, tile=tile, overlap=args.gopro_overlap)
        return

    mode = ckpt.get("args", {}).get("mode", "3D") if args.mode == "auto" else args.mode
    test_root = os.path.join(args.data_root, "Test")

    res = {
        "ckpt": args.ckpt,
        "mode": mode,
        "params_m": round(params_m, 3),
        "metrics": {},
    }
    print(f"=== FSBRNet Blind Evaluation ({mode}) | Params: {params_m:.2f}M | ckpt: {args.ckpt} ===", flush=True)

    for s in [15, 25, 50, 75]:
        r = eval_denoise(net, os.path.join(test_root, "Denoise", "bsd68"), s, device)
        if r:
            res["metrics"][f"cbsd68_s{s}"] = r
            print(f"  CBSD68 (sigma={s}): {r}", flush=True)

    for s in [15, 25, 50, 75]:
        r = eval_denoise(net, os.path.join(test_root, "Denoise", "urban100"), s, device)
        if r:
            res["metrics"][f"urban100_s{s}"] = r
            print(f"  Urban100 (sigma={s}): {r}", flush=True)

    r_rain = eval_rain100l(net, test_root, device)
    if r_rain:
        res["metrics"]["rain100L"] = r_rain
        print(f"  Rain100L: {r_rain}", flush=True)

    r_sots = eval_sots(net, test_root, device, "outdoor")
    if r_sots:
        res["metrics"]["sots_outdoor"] = r_sots
        print(f"  SOTS-Outdoor: {r_sots}", flush=True)

    m = res["metrics"]
    if all(k in m for k in ("cbsd68_s15", "cbsd68_s25", "cbsd68_s50", "rain100L", "sots_outdoor")):
        avg3_p = np.mean([
            m["cbsd68_s15"]["psnr"], m["cbsd68_s25"]["psnr"], m["cbsd68_s50"]["psnr"],
            m["rain100L"]["psnr_y"], m["sots_outdoor"]["psnr"],
        ])
        avg3_s = np.mean([
            m["cbsd68_s15"]["ssim"], m["cbsd68_s25"]["ssim"], m["cbsd68_s50"]["ssim"],
            m["rain100L"]["ssim_y"], m["sots_outdoor"]["ssim"],
        ])
        res["summary_3d"] = {"psnr": round(float(avg3_p), 2), "ssim": round(float(avg3_s), 4)}
        print(f">>> 3D Five-Task Mean: {res['summary_3d']}", flush=True)

    if mode == "5D":
        gopro_tile = args.gopro_tile if args.gopro_tile > 0 else None
        r_gopro = eval_paired_dir(
            net,
            os.path.join(test_root, "Deblur", "GoPro", "blur"),
            os.path.join(test_root, "Deblur", "GoPro", "sharp"),
            device,
            tile=gopro_tile,
            overlap=args.gopro_overlap,
        )
        if r_gopro:
            res["metrics"]["gopro"] = r_gopro
            print(f"  GoPro (tile={gopro_tile}): {r_gopro}", flush=True)

        r_lol = eval_paired_dir(
            net,
            os.path.join(test_root, "Lowlight", "LOL-v1", "low"),
            os.path.join(test_root, "Lowlight", "LOL-v1", "high"),
            device,
            tile=None,
        )
        if r_lol:
            res["metrics"]["lol_v1"] = r_lol
            print(f"  LOL-v1: {r_lol}", flush=True)

        if all(k in m for k in ("cbsd68_s25", "rain100L", "sots_outdoor", "gopro", "lol_v1")):
            avg5_p = np.mean([
                m["cbsd68_s25"]["psnr"], m["rain100L"]["psnr_y"], m["sots_outdoor"]["psnr"],
                m["gopro"]["psnr"], m["lol_v1"]["psnr"],
            ])
            avg5_s = np.mean([
                m["cbsd68_s25"]["ssim"], m["rain100L"]["ssim_y"], m["sots_outdoor"]["ssim"],
                m["gopro"]["ssim"], m["lol_v1"]["ssim"],
            ])
            res["summary_5d"] = {"psnr": round(float(avg5_p), 2), "ssim": round(float(avg5_s), 4)}
            print(f">>> 5D Five-Task Mean: {res['summary_5d']}", flush=True)

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"Saved metrics -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
