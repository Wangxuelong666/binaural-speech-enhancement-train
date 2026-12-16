"""
Pure-PyTorch training script for Binaural Speech Enhancement (BSEtrain).
Supports CPU debugging, single-GPU, multi-GPU DDP, and automatic crash-safe resume
(`auto_resume: true`) with atomic per-epoch checkpointing (`checkpoints/latest.tar`).
"""

import argparse
import csv
import os
import random
import shutil
from datetime import datetime
from glob import glob
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from joblib import Parallel, delayed
from omegaconf import OmegaConf
from tqdm import tqdm

from dataloader import BinauralDataset
from distributed_utils import reduce_value
from loss_factory import build_loss
from metrics import compute_binaural_metrics
from models import build_model
from scheduler import LinearWarmupCosineAnnealingLR as WarmupLR

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None


def set_seed(seed: int = 43):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _eval_sample(clean_lr, enh_lr, real_len, sr):
    return compute_binaural_metrics(clean_lr[:, :real_len], enh_lr[:, :real_len], sr=sr, with_mbstoi=False)


def _atomic_torch_save(obj, path: str):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _safe_torch_load(path: str, map_location):
    """Compatible with both PyTorch 1.x and PyTorch 2.6+ (weights_only default change)."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def run(rank, config, args):
    if args.world_size > 1:
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(config.get("DDP", {}).get("master_port", 12355))
        dist.init_process_group("nccl", rank=rank, world_size=args.world_size)
        torch.cuda.set_device(rank)
        dist.barrier()

    args.rank = rank
    args.device = torch.device("cpu") if args.use_cpu else torch.device(f"cuda:{rank}")
    shuffle = False if args.world_size > 1 else True

    train_dataset = BinauralDataset(**config["train_dataset"])
    train_sampler = (
        torch.utils.data.distributed.DistributedSampler(train_dataset) if args.world_size > 1 else None
    )
    train_dataloader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        sampler=train_sampler,
        shuffle=shuffle,
        **config["train_dataloader"],
    )

    val_dataset = BinauralDataset(**config["validation_dataset"])
    val_sampler = (
        torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False) if args.world_size > 1 else None
    )
    val_dataloader = torch.utils.data.DataLoader(
        dataset=val_dataset,
        sampler=val_sampler,
        shuffle=False,
        **config["validation_dataloader"],
    )

    net_cfg = OmegaConf.to_container(config["network_config"], resolve=True)
    model_name = net_cfg.pop("name", "GTCRN_Half_Binaural")
    model = build_model(model_name, **net_cfg).to(args.device)
    if args.rank == 0:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[Model] {model_name} initialized ({n_params / 1e3:.2f}K params)")
    if args.world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])

    optimizer = torch.optim.Adam(params=model.parameters(), **config["optimizer"])
    scheduler = WarmupLR(optimizer, **config["scheduler"]["kwargs"])

    loss_cfg = OmegaConf.to_container(config["loss"], resolve=True)
    loss_name = loss_cfg.pop("name", "BinauralHybridLoss")
    loss_func = build_loss(loss_name, **loss_cfg).to(args.device)

    trainer = BinauralTrainer(
        config=config,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_func=loss_func,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        train_sampler=train_sampler,
        args=args,
    )
    trainer.train()

    if args.world_size > 1:
        dist.destroy_process_group()


class BinauralTrainer:
    def __init__(
        self,
        config,
        model,
        optimizer,
        scheduler,
        loss_func,
        train_dataloader,
        val_dataloader,
        train_sampler,
        args,
    ):
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_func = loss_func
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.train_sampler = train_sampler
        self.rank = args.rank
        self.device = args.device
        self.world_size = args.world_size
        self.sr = int(config["samplerate"])

        tcfg = config["trainer"]
        self.epochs = int(tcfg["epochs"])
        self.save_checkpoint_interval = int(tcfg["save_checkpoint_interval"])
        self.clip_grad_norm_value = float(tcfg["clip_grad_norm_value"])
        self.resume = bool(tcfg.get("resume", False))
        self.auto_resume = bool(tcfg.get("auto_resume", False))
        self.val_n_jobs = int(tcfg.get("val_n_jobs", 1))
        self.val_metric_interval = max(1, int(tcfg.get("val_metric_interval", 1)))
        self.save_sample_interval = int(tcfg.get("save_sample_interval", 5))

        if self.auto_resume:
            # Fixed directory so restarts after power outage always find latest.tar automatically
            self.exp_path = str(tcfg["exp_path"])
        elif self.resume:
            self.exp_path = f"{tcfg['exp_path']}_{tcfg['resume_datetime']}"
        else:
            self.exp_path = f"{tcfg['exp_path']}_{datetime.now().strftime('%Y-%m-%d-%Hh%Mm%Ss')}"

        self.log_path = os.path.join(self.exp_path, "logs")
        self.checkpoint_path = os.path.join(self.exp_path, "checkpoints")
        self.sample_path = os.path.join(self.exp_path, "val_samples")
        self.code_path = os.path.join(self.exp_path, "codes")
        self.done_marker = os.path.join(self.exp_path, ".stage3_done")

        os.makedirs(self.log_path, exist_ok=True)
        os.makedirs(self.checkpoint_path, exist_ok=True)
        os.makedirs(self.sample_path, exist_ok=True)
        os.makedirs(self.code_path, exist_ok=True)

        self.writer = None
        self.metrics_csv = os.path.join(self.log_path, "metrics.csv")
        if self.rank == 0:
            OmegaConf.save(config, os.path.join(self.exp_path, "config.yaml"))
            project_dir = Path(__file__).parent
            for file in project_dir.iterdir():
                if file.is_file() and file.suffix in (".py", ".yaml", ".txt", ".md"):
                    shutil.copy2(file, self.code_path)
            shutil.copytree(project_dir / "models", Path(self.code_path) / "models", dirs_exist_ok=True)
            if SummaryWriter is not None:
                self.writer = SummaryWriter(self.log_path)

        self.start_epoch = 1
        self.best_score = -1e9
        self.state_dict_best = None

        if self.auto_resume or self.resume:
            self._try_resume_checkpoint(required=self.resume and not self.auto_resume)

    def _find_latest_checkpoint(self):
        latest = os.path.join(self.checkpoint_path, "latest.tar")
        if os.path.exists(latest):
            return latest
        ckpts = sorted(glob(os.path.join(self.checkpoint_path, "model_*.tar")))
        return ckpts[-1] if ckpts else None

    def _try_resume_checkpoint(self, required: bool = False):
        ckpt_path = self._find_latest_checkpoint()
        if ckpt_path is None:
            if required:
                raise FileNotFoundError(f"No checkpoints found in {self.checkpoint_path}")
            if self.rank == 0:
                print(f"[auto_resume] No existing checkpoint in {self.checkpoint_path}, starting fresh.")
            return

        checkpoint = _safe_torch_load(ckpt_path, map_location=self.device)
        self.start_epoch = int(checkpoint["epoch"]) + 1
        self.best_score = float(checkpoint.get("best_score", -1e9))
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        if self.world_size > 1:
            self.model.module.load_state_dict(checkpoint["model"])
        else:
            self.model.load_state_dict(checkpoint["model"])

        # Restore RNG states if present for reproducible continuation
        try:
            if "python_rng" in checkpoint:
                random.setstate(checkpoint["python_rng"])
            if "numpy_rng" in checkpoint:
                np.random.set_state(checkpoint["numpy_rng"])
            if "torch_rng" in checkpoint:
                torch.set_rng_state(checkpoint["torch_rng"].cpu())
            if torch.cuda.is_available() and checkpoint.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(checkpoint["cuda_rng"].cpu(), device=self.device)
        except Exception as exc:
            if self.rank == 0:
                print(f"[auto_resume] Note: could not restore RNG state ({exc}), continuing.")

        if self.rank == 0:
            print(
                f"[resume] Loaded {ckpt_path} (completed epoch {checkpoint['epoch']}, "
                f"best_score={self.best_score:.4f}); resuming from epoch {self.start_epoch}/{self.epochs}."
            )

    def _save_checkpoint(self, epoch, score, val_metrics):
        model_dict = self.model.module.state_dict() if self.world_size > 1 else self.model.state_dict()
        is_best = score > self.best_score
        if is_best:
            self.best_score = score

        state_dict = {
            "epoch": epoch,
            "best_score": self.best_score,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "model": model_dict,
            "val_metrics": val_metrics,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if torch.cuda.is_available() else None,
        }

        # Always atomically persist latest.tar every epoch for crash/power-outage safety
        _atomic_torch_save(state_dict, os.path.join(self.checkpoint_path, "latest.tar"))

        if epoch % self.save_checkpoint_interval == 0:
            _atomic_torch_save(state_dict, os.path.join(self.checkpoint_path, f"model_{str(epoch).zfill(3)}.tar"))

        if is_best:
            self.state_dict_best = state_dict
            _atomic_torch_save(state_dict, os.path.join(self.checkpoint_path, "best_model.tar"))

    def _train_epoch(self, epoch):
        self.model.train()
        if hasattr(self.train_dataloader.dataset, "sample_data_per_epoch"):
            self.train_dataloader.dataset.sample_data_per_epoch()

        running = {}
        bar = tqdm(self.train_dataloader, ncols=118, disable=(self.rank != 0))
        step = 0
        for step, (noisy, clean, _) in enumerate(bar, 1):
            noisy = noisy.to(self.device, non_blocking=True)
            clean = clean.to(self.device, non_blocking=True)

            enhanced = self.model(noisy)
            loss, details = self.loss_func(enhanced, clean, return_dict=True)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm_value)
            self.optimizer.step()

            if self.config["scheduler"]["update_interval"] == "step":
                self.scheduler.step()

            if self.world_size > 1:
                loss = reduce_value(loss)
            details["total"] = float(loss.detach())

            for k, v in details.items():
                running[k] = running.get(k, 0.0) + v

            bar.set_description(f"train[{epoch}/{self.epochs}]")
            bar.set_postfix(
                loss=f"{running['total']/step:.3f}",
                ild=f"{running.get('ild', 0.0)/step:.2f}",
                ipd=f"{running.get('ipd', 0.0)/step:.3f}",
            )

        avg = {k: v / max(step, 1) for k, v in running.items()}
        if self.rank == 0 and self.writer is not None:
            self.writer.add_scalar("train/lr", self.optimizer.param_groups[0]["lr"], epoch)
            for k, v in avg.items():
                self.writer.add_scalar(f"train/{k}", v, epoch)
        return avg

    @torch.inference_mode()
    def _validation_epoch(self, epoch, compute_metrics: bool = True):
        self.model.eval()
        total_loss = 0.0
        pesqs, stois, snrs, ilds, ipds = [], [], [], [], []

        bar = tqdm(self.val_dataloader, ncols=125, disable=(self.rank != 0))
        step = 0
        for step, (noisy, clean, real_len) in enumerate(bar, 1):
            noisy = noisy.to(self.device, non_blocking=True)
            clean = clean.to(self.device, non_blocking=True)

            enhanced = self.model(noisy)
            loss = self.loss_func(enhanced, clean)
            if self.world_size > 1:
                loss = reduce_value(loss)
            total_loss += float(loss.item())

            if compute_metrics:
                clean_np = clean.cpu().numpy()
                enh_np = enhanced.cpu().numpy()
                len_list = real_len.cpu().numpy()

                if self.val_n_jobs > 1 or self.val_n_jobs == -1:
                    batch_metrics = Parallel(n_jobs=self.val_n_jobs)(
                        delayed(_eval_sample)(c, e, int(L), self.sr)
                        for c, e, L in zip(clean_np, enh_np, len_list)
                    )
                else:
                    batch_metrics = [
                        _eval_sample(c, e, int(L), self.sr) for c, e, L in zip(clean_np, enh_np, len_list)
                    ]

                for m in batch_metrics:
                    if m["pesq"] is not None:
                        pesqs.append(m["pesq"])
                    stois.append(m["stoi"])
                    snrs.append(m["snr"])
                    ilds.append(m["delta_ild"])
                    ipds.append(m["delta_ipd"])

                if self.rank == 0 and (epoch == 1 or epoch % self.save_sample_interval == 0) and step <= 2:
                    noisy_path = os.path.join(self.sample_path, f"sample_{step}_noisy.wav")
                    clean_path = os.path.join(self.sample_path, f"sample_{step}_clean.wav")
                    enh_path = os.path.join(self.sample_path, f"sample_{step}_enh_epoch{str(epoch).zfill(3)}.wav")
                    if not os.path.exists(noisy_path):
                        sf.write(noisy_path, noisy[0].cpu().numpy().T, self.sr)
                        sf.write(clean_path, clean_np[0].T, self.sr)
                    sf.write(enh_path, enh_np[0].T, self.sr)

                bar.set_description(f"val  [{epoch}/{self.epochs}]")
                bar.set_postfix(
                    loss=f"{total_loss/step:.3f}",
                    pesq=f"{np.mean(pesqs) if pesqs else 0.0:.3f}",
                    dILD=f"{np.mean(ilds):.2f}dB",
                    dIPD=f"{np.mean(ipds):.3f}",
                )
            else:
                bar.set_description(f"val* [{epoch}/{self.epochs}]")
                bar.set_postfix(loss=f"{total_loss/step:.3f}")

        metrics = {
            "val_loss": total_loss / max(step, 1),
            "pesq": float(np.mean(pesqs)) if pesqs else None,
            "stoi": float(np.mean(stois)) if stois else None,
            "snr": float(np.mean(snrs)) if snrs else None,
            "delta_ild": float(np.mean(ilds)) if ilds else None,
            "delta_ipd": float(np.mean(ipds)) if ipds else None,
        }

        if self.rank == 0 and self.writer is not None:
            for k, v in metrics.items():
                if v is not None:
                    self.writer.add_scalar(f"val/{k}", v, epoch)
        return metrics

    def _append_csv(self, epoch, train_avg, val_metrics):
        row = {"epoch": epoch, "lr": self.optimizer.param_groups[0]["lr"]}
        for k, v in train_avg.items():
            row[f"train_{k}"] = round(v, 6)
        for k, v in val_metrics.items():
            row[f"val_{k}"] = "" if v is None else round(v, 6)
        write_header = not os.path.exists(self.metrics_csv)
        with open(self.metrics_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def train(self):
        if self.auto_resume and os.path.exists(self.done_marker) and self.start_epoch > self.epochs:
            if self.rank == 0:
                print(f"[auto_resume] Training already completed ({self.done_marker}), skipping.")
            return

        for epoch in range(self.start_epoch, self.epochs + 1):
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)

            train_avg = self._train_epoch(epoch)
            do_metrics = (epoch == 1) or (epoch % self.val_metric_interval == 0) or (epoch == self.epochs)
            val_metrics = self._validation_epoch(epoch, compute_metrics=do_metrics)

            if self.config["scheduler"]["update_interval"] == "epoch":
                self.scheduler.step()

            if do_metrics and val_metrics["pesq"] is not None:
                score = val_metrics["pesq"] - 0.05 * val_metrics["delta_ild"] - 0.2 * val_metrics["delta_ipd"]
            else:
                score = -1e9  # Do not overwrite best_model on loss-only epochs

            if self.rank == 0:
                self._append_csv(epoch, train_avg, val_metrics)
                if do_metrics and val_metrics["pesq"] is not None:
                    print(
                        f"[Epoch {epoch:03d}] train_loss={train_avg['total']:.4f} | "
                        f"val_loss={val_metrics['val_loss']:.4f}, PESQ={val_metrics['pesq']:.3f}, "
                        f"STOI={val_metrics['stoi']:.3f}, SNR={val_metrics['snr']:.2f}dB, "
                        f"dILD={val_metrics['delta_ild']:.2f}dB, dIPD={val_metrics['delta_ipd']:.3f}rad"
                    )
                else:
                    print(
                        f"[Epoch {epoch:03d}] train_loss={train_avg['total']:.4f} | "
                        f"val_loss={val_metrics['val_loss']:.4f} (metrics skipped; interval={self.val_metric_interval})"
                    )
                self._save_checkpoint(epoch, score, val_metrics)

        if self.rank == 0:
            if self.writer is not None:
                self.writer.close()
            Path(self.done_marker).write_text(f"completed_epochs={self.epochs}\n", encoding="utf-8")
            print(f"------------ Training done! Artifacts saved in: {self.exp_path} ------------")


def main():
    parser = argparse.ArgumentParser(description="Train Binaural GTCRN_Half")
    parser.add_argument("-C", "--config", default="configs/cfg_train_small.yaml")
    parser.add_argument("-D", "--device", default="0", help="GPU ids e.g. '0' or '0,1', or 'cpu'")
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()

    if args.device.lower() != "cpu":
        # Must set CUDA_VISIBLE_DEVICES BEFORE set_seed() or any torch.cuda.* call
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device

    set_seed(args.seed)
    config = OmegaConf.load(args.config)

    if args.device.lower() == "cpu" or not torch.cuda.is_available():
        if args.device.lower() != "cpu" and not torch.cuda.is_available():
            print("Warning: CUDA not available, falling back to CPU.")
        args.use_cpu = True
        args.world_size = 1
        run(0, config, args)
    else:
        args.use_cpu = False
        args.world_size = len(args.device.split(","))
        if args.world_size > 1:
            torch.multiprocessing.spawn(run, args=(config, args), nprocs=args.world_size, join=True)
        else:
            run(0, config, args)


if __name__ == "__main__":
    main()
