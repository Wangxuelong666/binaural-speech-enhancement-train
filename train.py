"""
Pure-PyTorch training script for Binaural Speech Enhancement (BSEtrain).
Supports CPU debugging, single-GPU, and multi-GPU DDP training.
Monitors binaural PESQ, STOI, joint SNR, Delta-ILD (dB), and wrapped Delta-IPD (rad).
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
from models.gtcrn_half_binaural import GTCRN_Half_Binaural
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


def run(rank, config, args):
    if args.world_size > 1:
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(config.get("DDP", {}).get("master_port", 12355))
        dist.init_process_group("nccl", rank=rank, world_size=args.world_size)
        torch.cuda.set_device(rank)
        dist.barrier()

    args.rank = rank
    if args.use_cpu:
        args.device = torch.device("cpu")
    else:
        args.device = torch.device(f"cuda:{rank}")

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

    model = GTCRN_Half_Binaural(**config["network_config"]).to(args.device)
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
        self.resume = bool(tcfg["resume"])
        self.val_n_jobs = int(tcfg.get("val_n_jobs", 1))
        self.save_sample_interval = int(tcfg.get("save_sample_interval", 5))

        if not self.resume:
            self.exp_path = f"{tcfg['exp_path']}_{datetime.now().strftime('%Y-%m-%d-%Hh%Mm%Ss')}"
        else:
            self.exp_path = f"{tcfg['exp_path']}_{tcfg['resume_datetime']}"

        self.log_path = os.path.join(self.exp_path, "logs")
        self.checkpoint_path = os.path.join(self.exp_path, "checkpoints")
        self.sample_path = os.path.join(self.exp_path, "val_samples")
        self.code_path = os.path.join(self.exp_path, "codes")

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

        if self.resume:
            self._resume_checkpoint()

    def _save_checkpoint(self, epoch, score, val_metrics):
        model_dict = self.model.module.state_dict() if self.world_size > 1 else self.model.state_dict()
        state_dict = {
            "epoch": epoch,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "model": model_dict,
            "val_metrics": val_metrics,
        }
        torch.save(state_dict, os.path.join(self.checkpoint_path, f"model_{str(epoch).zfill(3)}.tar"))
        if score > self.best_score:
            self.best_score = score
            self.state_dict_best = state_dict
            torch.save(state_dict, os.path.join(self.checkpoint_path, "best_model.tar"))

    def _resume_checkpoint(self):
        ckpts = sorted(glob(os.path.join(self.checkpoint_path, "model_*.tar")))
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints found in {self.checkpoint_path}")
        checkpoint = torch.load(ckpts[-1], map_location=self.device)
        self.start_epoch = checkpoint["epoch"] + 1
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        if self.world_size > 1:
            self.model.module.load_state_dict(checkpoint["model"])
        else:
            self.model.load_state_dict(checkpoint["model"])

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

            bar.set_description(f"train[{epoch}/{self.epochs + self.start_epoch - 1}]")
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
    def _validation_epoch(self, epoch):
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

            # Save stereo validation samples (sf.write expects (T, 2))
            if self.rank == 0 and (epoch == 1 or epoch % self.save_sample_interval == 0) and step <= 2:
                noisy_path = os.path.join(self.sample_path, f"sample_{step}_noisy.wav")
                clean_path = os.path.join(self.sample_path, f"sample_{step}_clean.wav")
                enh_path = os.path.join(self.sample_path, f"sample_{step}_enh_epoch{str(epoch).zfill(3)}.wav")
                if not os.path.exists(noisy_path):
                    sf.write(noisy_path, noisy[0].cpu().numpy().T, self.sr)
                    sf.write(clean_path, clean_np[0].T, self.sr)
                sf.write(enh_path, enh_np[0].T, self.sr)

            bar.set_description(f"val  [{epoch}/{self.epochs + self.start_epoch - 1}]")
            bar.set_postfix(
                loss=f"{total_loss/step:.3f}",
                pesq=f"{np.mean(pesqs) if pesqs else 0.0:.3f}",
                dILD=f"{np.mean(ilds):.2f}dB",
                dIPD=f"{np.mean(ipds):.3f}",
            )

        metrics = {
            "val_loss": total_loss / max(step, 1),
            "pesq": float(np.mean(pesqs)) if pesqs else 0.0,
            "stoi": float(np.mean(stois)) if stois else 0.0,
            "snr": float(np.mean(snrs)) if snrs else 0.0,
            "delta_ild": float(np.mean(ilds)) if ilds else 0.0,
            "delta_ipd": float(np.mean(ipds)) if ipds else 0.0,
        }

        if self.rank == 0 and self.writer is not None:
            for k, v in metrics.items():
                self.writer.add_scalar(f"val/{k}", v, epoch)
        return metrics

    def _append_csv(self, epoch, train_avg, val_metrics):
        row = {"epoch": epoch, "lr": self.optimizer.param_groups[0]["lr"]}
        for k, v in train_avg.items():
            row[f"train_{k}"] = round(v, 6)
        for k, v in val_metrics.items():
            row[f"val_{k}"] = round(v, 6)
        write_header = not os.path.exists(self.metrics_csv)
        with open(self.metrics_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def train(self):
        for epoch in range(self.start_epoch, self.epochs + self.start_epoch):
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)

            train_avg = self._train_epoch(epoch)
            val_metrics = self._validation_epoch(epoch)

            if self.config["scheduler"]["update_interval"] == "epoch":
                self.scheduler.step()

            # Selection score: reward higher PESQ while penalizing spatial cue distortion
            score = val_metrics["pesq"] - 0.05 * val_metrics["delta_ild"] - 0.2 * val_metrics["delta_ipd"]

            if self.rank == 0:
                self._append_csv(epoch, train_avg, val_metrics)
                print(
                    f"[Epoch {epoch:03d}] train_loss={train_avg['total']:.4f} | "
                    f"val_loss={val_metrics['val_loss']:.4f}, PESQ={val_metrics['pesq']:.3f}, "
                    f"STOI={val_metrics['stoi']:.3f}, SNR={val_metrics['snr']:.2f}dB, "
                    f"dILD={val_metrics['delta_ild']:.2f}dB, dIPD={val_metrics['delta_ipd']:.3f}rad"
                )
                if epoch % self.save_checkpoint_interval == 0:
                    self._save_checkpoint(epoch, score, val_metrics)

        if self.rank == 0:
            if self.writer is not None:
                self.writer.close()
            print(f"------------ Training done! Artifacts saved in: {self.exp_path} ------------")


def main():
    parser = argparse.ArgumentParser(description="Train Binaural GTCRN_Half")
    parser.add_argument("-C", "--config", default="configs/cfg_train_small.yaml")
    parser.add_argument("-D", "--device", default="0", help="GPU ids e.g. '0' or '0,1', or 'cpu'")
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()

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
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device
        args.world_size = len(args.device.split(","))
        if args.world_size > 1:
            torch.multiprocessing.spawn(run, args=(config, args), nprocs=args.world_size, join=True)
        else:
            run(0, config, args)


if __name__ == "__main__":
    main()
