import argparse
import csv
import glob
import math
import os
import time
import warnings
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from models.fsbrnet import FSBRNet
from utils.dataset_utils import AllInOneTrainDataset3D, AllInOneTrainDataset5D

warnings.filterwarnings("ignore")


def calc_psnr_np(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute PSNR (dB) on float32 images in [0, 1] with shape [H, W, 3]."""
    mse = np.mean((img1 - img2) ** 2)
    if mse < 1e-12:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


def fft_l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_f = torch.fft.rfft2(pred.float(), dim=(-2, -1))
    targ_f = torch.fft.rfft2(target.float(), dim=(-2, -1))
    return F.l1_loss(torch.view_as_real(pred_f), torch.view_as_real(targ_f))


def psnr_loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Differentiable shifted negative PSNR loss."""
    mse = ((pred.float() - target.float()) ** 2).mean(dim=(1, 2, 3))
    neg_psnr = (10.0 / math.log(10.0)) * torch.log(mse + 1e-8)
    return (45.0 + neg_psnr).mean()


def sobel_edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Horizontal and vertical 3x3 Sobel gradient L1 loss."""
    p = pred.float()
    t = target.float()
    kx = p.new_tensor([[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]).unsqueeze(0).repeat(3, 1, 1, 1)
    ky = p.new_tensor([[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]).unsqueeze(0).repeat(3, 1, 1, 1)
    gx_p = F.conv2d(p, kx, padding=1, groups=3)
    gy_p = F.conv2d(p, ky, padding=1, groups=3)
    gx_t = F.conv2d(t, kx, padding=1, groups=3)
    gy_t = F.conv2d(t, ky, padding=1, groups=3)
    return 0.5 * (F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t))


@torch.no_grad()
def infer_single_image(model, img_tensor, tile=None, tile_overlap=32):
    """Run blind inference on a [1, 3, H, W] tensor in [0, 1]."""
    _, _, H, W = img_tensor.shape
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if tile is None or (H <= tile and W <= tile):
            return model(img_tensor).float().clamp(0.0, 1.0)
        stride = tile - tile_overlap
        out_acc = torch.zeros_like(img_tensor, dtype=torch.float32)
        w_acc = torch.zeros_like(img_tensor, dtype=torch.float32)
        h_idx_list = list(range(0, max(1, H - tile + 1), stride))
        if h_idx_list[-1] + tile < H:
            h_idx_list.append(max(0, H - tile))
        w_idx_list = list(range(0, max(1, W - tile + 1), stride))
        if w_idx_list[-1] + tile < W:
            w_idx_list.append(max(0, W - tile))
        for hi in h_idx_list:
            for wi in w_idx_list:
                patch = img_tensor[:, :, hi : hi + tile, wi : wi + tile]
                out_acc[:, :, hi : hi + tile, wi : wi + tile] += model(patch).float()
                w_acc[:, :, hi : hi + tile, wi : wi + tile] += 1.0
        return (out_acc / w_acc.clamp(min=1.0)).clamp(0.0, 1.0)


@torch.no_grad()
def run_blind_validation(model, data_root: str, mode: str = "3D", device="cuda", max_sots=200):
    """Blind validation across standard 3D/5D benchmarks and unseen noise sigma=75."""
    model.eval()
    results = {}
    test_root = os.path.join(data_root, "Test")

    # 1. CBSD68 Denoising (sigma=15, 25, 50 + unseen sigma=75)
    cbsd_files = sorted(glob.glob(os.path.join(test_root, "Denoise", "bsd68", "*")))
    cbsd_files = [f for f in cbsd_files if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
    if cbsd_files:
        for sigma in [15, 25, 50, 75]:
            rng = np.random.RandomState(42 + sigma)
            psnrs = []
            for fp in cbsd_files:
                clean = np.array(Image.open(fp).convert("RGB"), dtype=np.float32) / 255.0
                noise = rng.randn(*clean.shape).astype(np.float32) * (sigma / 255.0)
                noisy = np.clip(clean + noise, 0.0, 1.0)
                inp = torch.from_numpy(noisy).permute(2, 0, 1).unsqueeze(0).to(device)
                out = infer_single_image(model, inp)[0].permute(1, 2, 0).cpu().numpy()
                psnrs.append(calc_psnr_np(out, clean))
            key = f"cbsd68_s{sigma}" if sigma <= 50 else "unseen_s75"
            results[key] = float(np.mean(psnrs))

    # 2. Rain100L Deraining
    rain_files = sorted(glob.glob(os.path.join(test_root, "Derain", "Rain100L", "rainy", "rain-*.png")))
    if rain_files:
        psnrs = []
        for fp in rain_files:
            gt_fp = os.path.join(
                test_root, "Derain", "Rain100L", "norain-" + os.path.basename(fp).split("rain-")[-1]
            )
            if not os.path.exists(gt_fp):
                continue
            deg = np.array(Image.open(fp).convert("RGB"), dtype=np.float32) / 255.0
            gt = np.array(Image.open(gt_fp).convert("RGB"), dtype=np.float32) / 255.0
            inp = torch.from_numpy(deg).permute(2, 0, 1).unsqueeze(0).to(device)
            out = infer_single_image(model, inp)[0].permute(1, 2, 0).cpu().numpy()
            psnrs.append(calc_psnr_np(out, gt))
        if psnrs:
            results["rain100L"] = float(np.mean(psnrs))

    # 3. SOTS Outdoor Dehazing
    sots_hazy = sorted(glob.glob(os.path.join(test_root, "Dehaze", "SOTS", "outdoor", "hazy", "*")))
    if sots_hazy:
        if max_sots is not None and len(sots_hazy) > max_sots:
            step = max(1, len(sots_hazy) // max_sots)
            sots_hazy = sots_hazy[::step][:max_sots]
        psnrs = []
        for fp in sots_hazy:
            stem = os.path.basename(fp).split("_")[0]
            gt_candidates = glob.glob(os.path.join(test_root, "Dehaze", "SOTS", "outdoor", "gt", stem + ".*"))
            if not gt_candidates:
                continue
            deg = np.array(Image.open(fp).convert("RGB"), dtype=np.float32) / 255.0
            gt = np.array(Image.open(gt_candidates[0]).convert("RGB"), dtype=np.float32) / 255.0
            dh, dw = deg.shape[:2]
            gh, gw = gt.shape[:2]
            H, W = min(dh, gh), min(dw, gw)
            y0, x0 = (gh - H) // 2, (gw - W) // 2
            y1, x1 = (dh - H) // 2, (dw - W) // 2
            deg, gt = deg[y1 : y1 + H, x1 : x1 + W], gt[y0 : y0 + H, x0 : x0 + W]
            inp = torch.from_numpy(deg).permute(2, 0, 1).unsqueeze(0).to(device)
            out = infer_single_image(model, inp)[0].permute(1, 2, 0).cpu().numpy()
            psnrs.append(calc_psnr_np(out, gt))
        if psnrs:
            results["sots_out"] = float(np.mean(psnrs))

    # 4. Additional 5D benchmarks: LOL-v1 and GoPro
    if mode == "5D":
        lol_low = sorted(glob.glob(os.path.join(test_root, "Lowlight", "LOL-v1", "low", "*")))
        if lol_low:
            psnrs = []
            for fp in lol_low:
                gt_fp = os.path.join(test_root, "Lowlight", "LOL-v1", "high", os.path.basename(fp))
                if not os.path.exists(gt_fp):
                    continue
                deg = np.array(Image.open(fp).convert("RGB"), dtype=np.float32) / 255.0
                gt = np.array(Image.open(gt_fp).convert("RGB"), dtype=np.float32) / 255.0
                inp = torch.from_numpy(deg).permute(2, 0, 1).unsqueeze(0).to(device)
                out = infer_single_image(model, inp, tile=512)[0].permute(1, 2, 0).cpu().numpy()
                psnrs.append(calc_psnr_np(out, gt))
            if psnrs:
                results["lol_v1"] = float(np.mean(psnrs))

        gopro_blur = sorted(glob.glob(os.path.join(test_root, "Deblur", "GoPro", "blur", "*")))
        if gopro_blur:
            step = max(1, len(gopro_blur) // 100)
            psnrs = []
            for fp in gopro_blur[::step][:100]:
                gt_fp = os.path.join(test_root, "Deblur", "GoPro", "sharp", os.path.basename(fp))
                if not os.path.exists(gt_fp):
                    continue
                deg = np.array(Image.open(fp).convert("RGB"), dtype=np.float32) / 255.0
                gt = np.array(Image.open(gt_fp).convert("RGB"), dtype=np.float32) / 255.0
                inp = torch.from_numpy(deg).permute(2, 0, 1).unsqueeze(0).to(device)
                out = infer_single_image(model, inp, tile=512)[0].permute(1, 2, 0).cpu().numpy()
                psnrs.append(calc_psnr_np(out, gt))
            if psnrs:
                results["gopro"] = float(np.mean(psnrs))

    core_keys = [k for k in ["cbsd68_s25", "rain100L", "sots_out", "gopro", "lol_v1"] if k in results]
    results["avg_psnr"] = float(np.mean([results[k] for k in core_keys])) if core_keys else 0.0

    model.train()
    torch.cuda.empty_cache()
    return results


def build_lr_lambda(warmup_epochs: int, total_epochs: int, min_lr_ratio: float = 1e-3):
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_lambda


def save_ckpt_atomic(state: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def parse_args():
    parser = argparse.ArgumentParser(description="FSBRNet Training (3D/5D Blind All-in-One Image Restoration)")
    parser.add_argument("--exp_name", type=str, default="fsbrnet_3d")
    parser.add_argument("--mode", type=str, default="3D", choices=["3D", "5D"])
    parser.add_argument("--data_root", type=str, default="./data", help="Root folder containing Train/ and Test/")
    parser.add_argument("--data_file_dir", type=str, default="./data_dir", help="Folder with split list txt files")
    parser.add_argument("--output_dir", type=str, default="./checkpoints", help="Directory to save model checkpoints")
    parser.add_argument("--log_dir", type=str, default="./logs", help="Directory to save logs and TensorBoard events")

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup_epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--val_freq", type=int, default=5)
    parser.add_argument("--save_freq", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    # Architecture flags (defaults match the paper's 19.82M / 21.79 GMACs unified FSBRNet)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--enc_blks", type=str, default="2,2,4,18", help="Encoder NAFBlock counts per stage")
    parser.add_argument("--dec_blks", type=str, default="2,2,2,2", help="Decoder NAFBlock counts per stage")
    parser.add_argument("--num_atoms", type=int, default=32)
    parser.add_argument("--topk", type=int, default=32, help="Top-k retrieval atoms (32 = full soft retrieval)")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--max_scale", type=float, default=15.0)
    parser.add_argument("--no_fsodb", action="store_true", help="Ablation: replace FS-ODB with single spatial bank")
    parser.add_argument("--no_rbsc", action="store_true", help="Ablation: disable Pass-2 self-calibration (RBSC)")
    parser.add_argument("--no_salr", action="store_true", help="Ablation: disable multi-scale SALR-Mod")
    parser.add_argument("--no_norm_res", action="store_true", help="Ablation: disable RMS residual normalization")

    # Loss weights
    parser.add_argument("--w_fft", type=float, default=0.125)
    parser.add_argument("--w_psnr", type=float, default=0.005)
    parser.add_argument("--w_edge", type=float, default=0.05)
    parser.add_argument("--w_coarse", type=float, default=0.2)
    parser.add_argument("--w_ortho", type=float, default=0.05)
    parser.add_argument("--w_distill", type=float, default=0.05)

    parser.add_argument("--init_ckpt", type=str, default="", help="Stage-1 checkpoint path for Stage-2 fine-tuning")
    parser.add_argument("--auto_resume", action="store_true")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile")
    parser.add_argument("--max_steps", type=int, default=0, help="If >0, stop after N steps (quick smoke test)")
    return parser.parse_args()


def main():
    args = parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = os.path.join(args.output_dir, args.exp_name)
    tb_dir = os.path.join(args.log_dir, "tb", args.exp_name)
    csv_path = os.path.join(args.log_dir, f"{args.exp_name}_metrics.csv")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    train_root = os.path.join(args.data_root, "Train")
    if args.mode == "3D":
        ds_args = SimpleNamespace(
            data_file_dir=args.data_file_dir,
            denoise_dir=os.path.join(train_root, "Denoise"),
            derain_dir=os.path.join(train_root, "Derain"),
            dehaze_dir=os.path.join(train_root, "Dehaze"),
            de_type=["denoise_15", "denoise_25", "denoise_50", "derain", "dehaze"],
            patch_size=args.patch_size,
        )
        trainset = AllInOneTrainDataset3D(ds_args)
    else:
        ds_args = SimpleNamespace(
            data_file_dir=args.data_file_dir,
            denoise_dir=os.path.join(train_root, "Denoise"),
            derain_dir=os.path.join(train_root, "Derain"),
            dehaze_dir=os.path.join(train_root, "Dehaze"),
            deblur_dir=os.path.join(train_root, "Deblur"),
            lowlight_dir=os.path.join(train_root, "Lowlight"),
            de_type=["denoise_15", "denoise_25", "denoise_50", "derain", "dehaze", "deblur", "lowlight"],
            patch_size=args.patch_size,
        )
        trainset = AllInOneTrainDataset5D(ds_args)

    trainloader = DataLoader(
        trainset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )

    enc_blk_nums = tuple(int(x) for x in args.enc_blks.split(","))
    dec_blk_nums = tuple(int(x) for x in args.dec_blks.split(","))
    raw_model = FSBRNet(
        width=args.width,
        enc_blk_nums=enc_blk_nums,
        dec_blk_nums=dec_blk_nums,
        num_atoms=args.num_atoms,
        topk=args.topk,
        rank=args.rank,
        use_fsodb=(not args.no_fsodb),
        use_rbsc=(not args.no_rbsc),
        use_salr=(not args.no_salr),
        norm_res=(not args.no_norm_res),
        max_scale=args.max_scale,
    ).to(device)

    n_params = sum(p.numel() for p in raw_model.parameters()) / 1e6
    print(
        f"=== FSBRNet | Exp: {args.exp_name} | Mode: {args.mode} | Params: {n_params:.2f}M | "
        f"Enc={enc_blk_nums} Dec={dec_blk_nums} ===",
        flush=True,
    )

    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=build_lr_lambda(args.warmup_epochs, args.epochs)
    )

    start_epoch = 0
    best_avg_psnr = -1.0
    last_ckpt_path = os.path.join(ckpt_dir, "last.ckpt")
    if args.auto_resume and os.path.exists(last_ckpt_path):
        ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_avg_psnr = ckpt.get("best_avg_psnr", -1.0)
        print(f"[Resume] Loaded {last_ckpt_path} at epoch {start_epoch}", flush=True)
    elif args.init_ckpt and os.path.exists(args.init_ckpt):
        ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model"], strict=True)
        print(f"[Init] Loaded weights from {args.init_ckpt}", flush=True)

    model = torch.compile(raw_model) if args.compile else raw_model

    writer = SummaryWriter(log_dir=tb_dir)
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow([
                "epoch", "train_loss", "train_psnr", "lr", "avg_psnr",
                "cbsd68_s15", "cbsd68_s25", "cbsd68_s50", "unseen_s75",
                "rain100L", "sots_out", "gopro", "lol_v1", "epoch_sec",
            ])

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t_ep = time.time()
        sum_loss = 0.0
        sum_psnr = 0.0
        n_batches = 0
        nan_skips = 0

        for step, (_, degrad_patch, clean_patch) in enumerate(trainloader):
            degrad_patch = degrad_patch.to(device, non_blocking=True)
            clean_patch = clean_patch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_dict = model(degrad_patch, clean=clean_patch, return_aux=True)
                restored = out_dict["restored"]
                loss = F.l1_loss(restored, clean_patch) + fft_l1_loss(restored, clean_patch) * args.w_fft
                if args.w_psnr > 0:
                    loss = loss + psnr_loss_fn(restored, clean_patch) * args.w_psnr
                if args.w_edge > 0:
                    loss = loss + sobel_edge_loss(restored, clean_patch) * args.w_edge
                if out_dict["coarse"] is not None and args.w_coarse > 0:
                    loss = loss + F.l1_loss(out_dict["coarse"], clean_patch) * args.w_coarse
                if args.w_ortho > 0:
                    loss = loss + out_dict["ortho_loss"] * args.w_ortho
                if args.w_distill > 0:
                    loss = loss + out_dict["res_distill_loss"] * args.w_distill

            if not torch.isfinite(loss):
                nan_skips += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=0.5)
            optimizer.step()

            with torch.no_grad():
                mse = F.mse_loss(restored.float().clamp(0.0, 1.0), clean_patch.float()).item()
                batch_psnr = 10.0 * math.log10(1.0 / max(mse, 1e-10))

            sum_loss += loss.item()
            sum_psnr += batch_psnr
            n_batches += 1

            if (step + 1) % 200 == 0 or (args.max_steps > 0 and n_batches >= args.max_steps):
                vram = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0
                print(
                    f"[Ep {epoch+1:03d}/{args.epochs} | Step {step+1:04d}/{len(trainloader)}] "
                    f"loss={sum_loss/n_batches:.4f} psnr={sum_psnr/n_batches:.2f}dB "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} vram={vram:.0f}MB",
                    flush=True,
                )

            if args.max_steps > 0 and n_batches >= args.max_steps:
                break

        scheduler.step()
        ep_sec = time.time() - t_ep
        avg_loss = sum_loss / max(1, n_batches)
        avg_tr_psnr = sum_psnr / max(1, n_batches)
        cur_lr = optimizer.param_groups[0]["lr"]

        writer.add_scalar("train/loss", avg_loss, epoch + 1)
        writer.add_scalar("train/psnr", avg_tr_psnr, epoch + 1)
        writer.add_scalar("train/lr", cur_lr, epoch + 1)

        val_res = {}
        do_val = (
            args.max_steps > 0
            or (epoch + 1) == 1
            or ((epoch + 1) % args.val_freq == 0)
            or (epoch + 1) == args.epochs
        )
        if do_val:
            try:
                max_sots = None if (epoch + 1) == args.epochs else 200
                val_res = run_blind_validation(
                    raw_model, data_root=args.data_root, mode=args.mode, device=device, max_sots=max_sots
                )
                for k, v in val_res.items():
                    writer.add_scalar(f"val/{k}", v, epoch + 1)
                val_str = " | ".join(f"{k}={v:.2f}" for k, v in val_res.items())
                print(f"[VAL Ep {epoch+1:03d}] {val_str}", flush=True)
            except Exception as e:
                print(f"[WARN] Validation skipped at epoch {epoch+1}: {e}", flush=True)

        print(
            f">>> Epoch {epoch+1:03d}/{args.epochs} DONE in {ep_sec:.1f}s | "
            f"loss={avg_loss:.4f} | tr_psnr={avg_tr_psnr:.2f} | nan_skips={nan_skips}",
            flush=True,
        )

        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch + 1,
                f"{avg_loss:.5f}",
                f"{avg_tr_psnr:.3f}",
                f"{cur_lr:.2e}",
                f"{val_res.get('avg_psnr', ''):.3f}" if "avg_psnr" in val_res else "",
                f"{val_res.get('cbsd68_s15', ''):.3f}" if "cbsd68_s15" in val_res else "",
                f"{val_res.get('cbsd68_s25', ''):.3f}" if "cbsd68_s25" in val_res else "",
                f"{val_res.get('cbsd68_s50', ''):.3f}" if "cbsd68_s50" in val_res else "",
                f"{val_res.get('unseen_s75', ''):.3f}" if "unseen_s75" in val_res else "",
                f"{val_res.get('rain100L', ''):.3f}" if "rain100L" in val_res else "",
                f"{val_res.get('sots_out', ''):.3f}" if "sots_out" in val_res else "",
                f"{val_res.get('gopro', ''):.3f}" if "gopro" in val_res else "",
                f"{val_res.get('lol_v1', ''):.3f}" if "lol_v1" in val_res else "",
                f"{ep_sec:.1f}",
            ])

        state = {
            "epoch": epoch,
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_avg_psnr": best_avg_psnr,
            "args": vars(args),
        }
        if (epoch + 1) % args.save_freq == 0 or (epoch + 1) == args.epochs or args.max_steps > 0:
            save_ckpt_atomic(state, last_ckpt_path)

        if "avg_psnr" in val_res and val_res["avg_psnr"] > best_avg_psnr:
            best_avg_psnr = val_res["avg_psnr"]
            state["best_avg_psnr"] = best_avg_psnr
            save_ckpt_atomic(state, os.path.join(ckpt_dir, "best.ckpt"))
            print(f"[CKPT] New best avg_psnr={best_avg_psnr:.2f} dB saved.", flush=True)

        if args.max_steps > 0:
            break

    writer.close()


if __name__ == "__main__":
    main()
