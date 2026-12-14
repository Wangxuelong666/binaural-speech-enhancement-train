"""
Download a lightweight raw subset of the three official binaural dataset sources
defined in `双耳实验_数据集与开源代码来源.md`:
  1. HUTUBS measured HRIR (.sofa) from sofacoustics.org
  2. SPIB NOISE-ROM-0 / NOISEX (.mat) from spib.linse.ufsc.br
  3. VCTK 0.92 mic2 clean speech (.flac) via HTTP Range partial ZIP extraction
     from the official University of Edinburgh DataShare bitstream (avoids
     downloading the entire 11.7 GB archive when building a small dev set).
"""

import argparse
import io
import os
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm


HUTUBS_BASE = "https://sofacoustics.org/data/database/hutubs/"
SPIB_BASE = "https://spib.linse.ufsc.br/data/noise/"
VCTK_URL = "https://datashare.ed.ac.uk/server/api/core/bitstreams/535f4286-e54c-4038-838c-a02285e32cb2/content"

SPIB_NOISES = ["white", "pink", "factory1", "babble", "volvo"]
# Disjoint HUTUBS subject IDs (excluding duplicate subjects 88 and 96)
DEFAULT_HUTUBS_IDS = list(range(1, 13))  # 1..8 train, 9..10 val, 11..12 test


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP Range requests."""

    def __init__(self, url: str, chunk_cache_size: int = 262144, timeout: int = 30):
        self.url = url
        self.timeout = timeout
        self.chunk_cache_size = chunk_cache_size
        self._pos = 0
        self._cache_start = 0
        self._cache_data = b""

        req = urllib.request.Request(
            url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            self.size = int(resp.headers["Content-Length"])
            accept_ranges = resp.headers.get("Accept-Ranges", "")
            if "bytes" not in accept_ranges.lower():
                raise RuntimeError(f"Server does not support Range requests: {url}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        self._pos = max(0, min(self.size, new_pos))
        return self._pos

    def _fetch_range(self, start: int, end: int) -> bytes:
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    self.url,
                    headers={
                        "User-Agent": "Mozilla/5.0",
                        "Range": f"bytes={start}-{end}",
                    },
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return resp.read()
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return b""

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self._pos
        end_pos = min(self.size, self._pos + size)

        # Serve from cache if fully contained
        cache_end = self._cache_start + len(self._cache_data)
        if self._cache_start <= self._pos and end_pos <= cache_end:
            offset = self._pos - self._cache_start
            data = self._cache_data[offset : offset + (end_pos - self._pos)]
            self._pos = end_pos
            return data

        # Fetch at least chunk_cache_size if request is small
        fetch_len = max(end_pos - self._pos, self.chunk_cache_size)
        fetch_end = min(self.size - 1, self._pos + fetch_len - 1)
        data = self._fetch_range(self._pos, fetch_end)
        self._cache_start = self._pos
        self._cache_data = data

        out = data[: end_pos - self._pos]
        self._pos += len(out)
        return out


def download_file(url: str, dst: Path, desc: str = "") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length", 0)) or None
                with open(tmp, "wb") as f, tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc=desc or dst.name,
                    leave=False,
                ) as pbar:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        f.write(chunk)
                        pbar.update(len(chunk))
            tmp.replace(dst)
            return
        except Exception as exc:
            if tmp.exists():
                tmp.unlink()
            if attempt == 3:
                raise RuntimeError(f"Failed downloading {url}: {exc}") from exc
            time.sleep(2 * (attempt + 1))


def download_hutubs(out_dir: Path, subject_ids: list) -> None:
    print(f"[1/3] Downloading {len(subject_ids)} HUTUBS measured HRIR .sofa files...")
    for sid in tqdm(subject_ids, desc="HUTUBS"):
        if sid in (88, 96):
            continue
        fname = f"pp{sid}_HRIRs_measured.sofa"
        download_file(HUTUBS_BASE + fname, out_dir / fname, desc=fname)


def download_spib(out_dir: Path) -> None:
    print(f"[2/3] Downloading {len(SPIB_NOISES)} SPIB NOISE-ROM-0 .mat files...")
    for name in tqdm(SPIB_NOISES, desc="SPIB"):
        fname = f"{name}.mat"
        download_file(SPIB_BASE + fname, out_dir / fname, desc=fname)


def download_vctk_subset(
    out_dir: Path,
    num_speakers: int = 12,
    utts_per_speaker: int = 25,
    min_compressed_bytes: int = 55000,
) -> None:
    print(
        f"[3/3] Extracting VCTK 0.92 mic2 subset via HTTP Range "
        f"({num_speakers} speakers x {utts_per_speaker} utterances)..."
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    remote_f = HTTPRangeFile(VCTK_URL, chunk_cache_size=512 * 1024)
    print(f"  Opened remote VCTK archive ({remote_f.size / 1e9:.2f} GB), reading ZIP index...")

    with zipfile.ZipFile(remote_f, "r") as zf:
        spk_to_infos = defaultdict(list)
        for info in zf.infolist():
            name = info.filename
            if not name.endswith("_mic2.flac"):
                continue
            if "wav48_silence_trimmed/" not in name:
                continue
            if info.file_size < min_compressed_bytes:
                continue
            parts = name.split("/")
            spk = parts[-2]
            spk_to_infos[spk].append(info)

        eligible_spks = sorted(
            [s for s, infos in spk_to_infos.items() if len(infos) >= utts_per_speaker]
        )
        selected_spks = eligible_spks[:num_speakers]
        print(f"  Selected {len(selected_spks)} speakers: {selected_spks}")

        tasks = []
        for spk in selected_spks:
            # Sort by filename for deterministic selection
            infos = sorted(spk_to_infos[spk], key=lambda x: x.filename)[:utts_per_speaker]
            for info in infos:
                rel = Path(spk) / Path(info.filename).name
                tasks.append((info, out_dir / rel))

        # Sort by ZIP byte offset so nearby entries reuse the HTTP range buffer
        tasks.sort(key=lambda x: x[0].header_offset)
        skipped = 0
        for info, dst in tqdm(tasks, desc="VCTK mic2"):
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and dst.stat().st_size == info.file_size:
                skipped += 1
                continue
            # Sort/read individually; each .flac is ~60-180 KB
            data = zf.read(info)
            with open(dst, "wb") as f:
                f.write(data)
        print(f"  Done VCTK subset: {len(tasks)} files ready ({skipped} already existed).")


def download_vctk_full(out_dir: Path, archive_path: Path) -> None:
    """Download the full VCTK 0.92 zip and extract only *_mic2.flac files."""
    print("[3/3] Downloading full VCTK 0.92 archive (~11.7 GB) and extracting *_mic2.flac...")
    download_file(VCTK_URL, archive_path, desc="VCTK-Corpus-0.92.zip")
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    skipped = 0
    with zipfile.ZipFile(archive_path, "r") as zf:
        infos = [
            info
            for info in zf.infolist()
            if info.filename.endswith("_mic2.flac") and "wav48_silence_trimmed/" in info.filename
        ]
        for info in tqdm(infos, desc="Extracting VCTK mic2"):
            parts = info.filename.split("/")
            dst = out_dir / parts[-2] / Path(info.filename).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and dst.stat().st_size == info.file_size:
                skipped += 1
                continue
            with open(dst, "wb") as f:
                f.write(zf.read(info))
            extracted += 1
    print(f"  Done full VCTK mic2: {extracted} extracted, {skipped} skipped.")


def main():
    parser = argparse.ArgumentParser(description="Download binaural raw assets (subset or full).")
    parser.add_argument(
        "--raw_root",
        type=str,
        default=r"D:\project\dalunwen\binaural_data\raw",
        help="Root directory to save raw assets.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Download full dataset: all 94 HUTUBS subjects (excl. 88/96), 5 SPIB noises, full VCTK 0.92 mic2.",
    )
    parser.add_argument("--num_speakers", type=int, default=12, help="Subset mode: number of VCTK speakers.")
    parser.add_argument("--utts_per_speaker", type=int, default=25, help="Subset mode: utterances per VCTK speaker.")
    parser.add_argument("--num_hrir", type=int, default=12, help="Subset mode: number of HUTUBS subjects.")
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    all_valid_hrir = [i for i in range(1, 97) if i not in (88, 96)]
    hrir_ids = all_valid_hrir if args.full else all_valid_hrir[: args.num_hrir]

    download_hutubs(raw_root / "hutubs_hrir", hrir_ids)
    download_spib(raw_root / "spib_noise")
    if args.full:
        download_vctk_full(raw_root / "vctk_mic2", raw_root / "VCTK-Corpus-0.92.zip")
    else:
        download_vctk_subset(
            raw_root / "vctk_mic2",
            num_speakers=args.num_speakers,
            utts_per_speaker=args.utts_per_speaker,
        )
    print(f"\nAll raw assets downloaded to: {raw_root}")


if __name__ == "__main__":
    main()
