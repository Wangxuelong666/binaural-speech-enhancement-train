"""
Stereo binaural dataset loader combining SEtrain's robustness (strict filename
pairing, active length handling, per-epoch sampling) with BCCTN's clean (2, T)
binaural tensor convention.
"""

import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset


class BinauralDataset(Dataset):
    def __init__(
        self,
        noisy_dir: str,
        clean_dir: str,
        fs: int = 16000,
        length_in_seconds: float = 2.0,
        num_data_tot: int = None,
        num_data_per_epoch: int = None,
        random_start_point: bool = False,
        train: bool = True,
        return_filename: bool = False,
    ):
        self.noisy_dir = Path(noisy_dir)
        self.clean_dir = Path(clean_dir)
        self.fs = int(fs)
        self.L = int(round(length_in_seconds * fs))
        self.random_start_point = random_start_point
        self.train = train
        self.return_filename = return_filename

        if not self.noisy_dir.is_dir():
            raise FileNotFoundError(f"noisy_dir not found: {self.noisy_dir}")
        if not self.clean_dir.is_dir():
            raise FileNotFoundError(f"clean_dir not found: {self.clean_dir}")

        noisy_files = sorted(self.noisy_dir.glob("*.wav"))
        paired_noisy = []
        paired_clean = []
        for nf in noisy_files:
            cf = self.clean_dir / nf.name
            if not cf.exists():
                raise FileNotFoundError(f"Missing clean pair for {nf.name} in {self.clean_dir}")
            info = sf.info(str(nf))
            if info.channels != 2:
                raise ValueError(f"Expected 2-channel binaural wav, got {info.channels} ch: {nf}")
            if info.samplerate != self.fs:
                raise ValueError(f"Expected sr={self.fs}, got {info.samplerate}: {nf}")
            paired_noisy.append(nf)
            paired_clean.append(cf)

        if num_data_tot is not None:
            paired_noisy = paired_noisy[:num_data_tot]
            paired_clean = paired_clean[:num_data_tot]

        self.noisy_database = paired_noisy
        self.clean_database = paired_clean
        self.num_data_per_epoch = (
            min(len(self.noisy_database), num_data_per_epoch)
            if num_data_per_epoch is not None
            else len(self.noisy_database)
        )

        self.sample_indices = list(range(len(self.noisy_database)))
        if self.train:
            self.sample_data_per_epoch()

    def sample_data_per_epoch(self):
        n = min(len(self.noisy_database), self.num_data_per_epoch)
        self.sample_indices = random.sample(range(len(self.noisy_database)), n)

    @staticmethod
    def _pad_or_crop_stereo(wav: np.ndarray, target_len: int) -> np.ndarray:
        """wav: (T, 2) -> (target_len, 2)"""
        t = wav.shape[0]
        if t >= target_len:
            return wav[:target_len]
        return np.pad(wav, ((0, target_len - t), (0, 0)), mode="constant")

    def __getitem__(self, idx: int):
        file_idx = self.sample_indices[idx] if self.train else idx
        noisy_path = self.noisy_database[file_idx]
        clean_path = self.clean_database[file_idx]

        info = sf.info(str(noisy_path))
        total_len = info.frames
        target_len = self.L

        if self.random_start_point and total_len > target_len:
            begin = np.random.randint(0, total_len - target_len + 1)
            noisy, _ = sf.read(str(noisy_path), dtype="float32", start=begin, stop=begin + target_len, always_2d=True)
            clean, _ = sf.read(str(clean_path), dtype="float32", start=begin, stop=begin + target_len, always_2d=True)
            real_len = target_len
        else:
            stop = min(total_len, target_len)
            noisy, _ = sf.read(str(noisy_path), dtype="float32", start=0, stop=stop, always_2d=True)
            clean, _ = sf.read(str(clean_path), dtype="float32", start=0, stop=stop, always_2d=True)
            real_len = stop

        noisy = self._pad_or_crop_stereo(noisy, target_len)
        clean = self._pad_or_crop_stereo(clean, target_len)

        # Transpose (T, 2) -> (2, T) to match (B, 2, L) binaural convention
        noisy_t = torch.from_numpy(np.ascontiguousarray(noisy.T))
        clean_t = torch.from_numpy(np.ascontiguousarray(clean.T))

        if self.return_filename:
            return noisy_t, clean_t, real_len, noisy_path.name
        return noisy_t, clean_t, real_len

    def __len__(self) -> int:
        return len(self.sample_indices) if self.train else len(self.noisy_database)
