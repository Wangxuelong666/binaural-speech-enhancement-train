"""
Download binaural raw assets (subset or full) with crash-safe breakpoint resume:
  1. HUTUBS measured HRIR (.sofa) from sofacoustics.org
  2. SPIB NOISE-ROM-0 / NOISEX (.mat) from spib.linse.ufsc.br
  3. VCTK 0.92 mic2 clean speech (.flac) from University of Edinburgh DataShare:
       - Subset mode: HTTP Range partial ZIP extraction (~30-50 MB)
       - Full mode:   Multi-connection breakpoint-resumable download via aria2c
                      (if installed) or HTTP Range .part resume fallback, plus
                      atomic skip-if-exists extraction of *_mic2.flac.
"""

import argparse
import io
import os
import shutil
import subprocess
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


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP Range requests."""

    def __init__(self, url: str, chunk_cache_size: int = 262144, timeout: int = 30):
        self.url = url
        self.timeout = timeout
        self.chunk_cache_size = chunk_cache_size
        self._pos = 0
        self._cache_start = 0
        self._cache_data = b""

        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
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
        for attempt in range(5):
            try:
                req = urllib.request.Request(
                    self.url,
                    headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"},
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return resp.read()
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2.0 * (attempt + 1))
        return b""

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self._pos
        end_pos = min(self.size, self._pos + size)

        cache_end = self._cache_start + len(self._cache_data)
        if self._cache_start <= self._pos and end_pos <= cache_end:
            offset = self._pos - self._cache_start
            data = self._cache_data[offset : offset + (end_pos - self._pos)]
            self._pos = end_pos
            return data

        fetch_len = max(end_pos - self._pos, self.chunk_cache_size)
        fetch_end = min(self.size - 1, self._pos + fetch_len - 1)
        data = self._fetch_range(self._pos, fetch_end)
        self._cache_start = self._pos
        self._cache_data = data

        out = data[: end_pos - self._pos]
        self._pos += len(out)
        return out


def _head_content_length(url: str, timeout: int = 30):
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            cl = resp.headers.get("Content-Length")
            ar = resp.headers.get("Accept-Ranges", "")
            return (int(cl) if cl else None), ("bytes" in ar.lower())
    except Exception:
        return None, False


def download_file_resumable(url: str, dst: Path, desc: str = "", use_aria2: bool = False) -> None:
    """
    Crash-safe resumable download:
      - Skips if dst already exists with complete size
      - Uses aria2c (-c -x 16 -s 16) for fast multi-connection breakpoint resume when requested & available
      - Falls back to HTTP Range .part append resume in pure Python
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    expected_size, supports_range = _head_content_length(url)

    if dst.exists() and dst.stat().st_size > 0:
        if expected_size is None or dst.stat().st_size == expected_size:
            return

    aria2_bin = shutil.which("aria2c") if use_aria2 else None
    if aria2_bin:
        print(f"  Using aria2c (16 connections, breakpoint resume) for {dst.name}...")
        # If an old .part file exists without .aria2 control file, remove it so aria2c manages cleanly
        old_part = dst.with_suffix(dst.suffix + ".part")
        if old_part.exists() and not Path(str(dst) + ".aria2").exists():
            old_part.unlink()
        cmd = [
            aria2_bin,
            "-c",
            "-x", "16",
            "-s", "16",
            "-k", "4M",
            "--file-allocation=none",
            "--auto-file-renaming=false",
            "--allow-overwrite=true",
            "--max-tries=0",
            "--retry-wait=5",
            "--timeout=60",
            "--connect-timeout=30",
            "--summary-interval=15",
            "--console-log-level=notice",
            "-d", str(dst.parent),
            "-o", dst.name,
            url,
        ]
        subprocess.run(cmd, check=True)
        if expected_size is not None and dst.stat().st_size != expected_size:
            raise RuntimeError(f"Downloaded size mismatch for {dst}: {dst.stat().st_size} != {expected_size}")
        return

    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(8):
        try:
            existing = tmp.stat().st_size if tmp.exists() else 0
            headers = {"User-Agent": "Mozilla/5.0"}
            mode = "wb"
            if existing > 0 and supports_range:
                if expected_size is not None and existing >= expected_size:
                    tmp.replace(dst)
                    return
                headers["Range"] = f"bytes={existing}-"
                mode = "ab"
            else:
                existing = 0

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if mode == "ab" and status != 206:
                    existing = 0
                    mode = "wb"
                rem = int(resp.headers.get("Content-Length", 0)) or None
                total = (existing + rem) if rem is not None else expected_size
                with open(tmp, mode) as f, tqdm(
                    total=total,
                    initial=existing,
                    unit="B",
                    unit_scale=True,
                    desc=desc or dst.name,
                    leave=False,
                ) as pbar:
                    while True:
                        chunk = resp.read(131072)
                        if not chunk:
                            break
                        f.write(chunk)
                        pbar.update(len(chunk))

            if expected_size is not None and tmp.stat().st_size != expected_size:
                raise IOError(f"Incomplete download: {tmp.stat().st_size}/{expected_size}")
            os.replace(tmp, dst)
            return
        except Exception as exc:
            if attempt == 7:
                raise RuntimeError(f"Failed downloading {url}: {exc}") from exc
            wait_s = min(30, 3 * (attempt + 1))
            print(f"  Download interrupted ({exc}), resuming in {wait_s}s...")
            time.sleep(wait_s)


def download_hutubs(out_dir: Path, subject_ids: list) -> None:
    print(f"[1/3] Ensuring {len(subject_ids)} HUTUBS measured HRIR .sofa files...")
    for sid in tqdm(subject_ids, desc="HUTUBS"):
        if sid in (88, 96):
            continue
        fname = f"pp{sid}_HRIRs_measured.sofa"
        download_file_resumable(HUTUBS_BASE + fname, out_dir / fname, desc=fname, use_aria2=False)


def download_spib(out_dir: Path) -> None:
    print(f"[2/3] Ensuring {len(SPIB_NOISES)} SPIB NOISE-ROM-0 .mat files...")
    for name in tqdm(SPIB_NOISES, desc="SPIB"):
        fname = f"{name}.mat"
        download_file_resumable(SPIB_BASE + fname, out_dir / fname, desc=fname, use_aria2=False)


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
            if not name.endswith("_mic2.flac") or "wav48_silence_trimmed/" not in name:
                continue
            if info.file_size < min_compressed_bytes:
                continue
            spk = name.split("/")[-2]
            spk_to_infos[spk].append(info)

        eligible_spks = sorted([s for s, infos in spk_to_infos.items() if len(infos) >= utts_per_speaker])
        selected_spks = eligible_spks[:num_speakers]
        print(f"  Selected {len(selected_spks)} speakers: {selected_spks}")

        tasks = []
        for spk in selected_spks:
            infos = sorted(spk_to_infos[spk], key=lambda x: x.filename)[:utts_per_speaker]
            for info in infos:
                tasks.append((info, out_dir / spk / Path(info.filename).name))

        tasks.sort(key=lambda x: x[0].header_offset)
        skipped = 0
        for info, dst in tqdm(tasks, desc="VCTK mic2"):
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and dst.stat().st_size == info.file_size:
                skipped += 1
                continue
            tmp = dst.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                f.write(zf.read(info))
            os.replace(tmp, dst)
        print(f"  Done VCTK subset: {len(tasks)} files ready ({skipped} already existed).")


def download_vctk_full(out_dir: Path, archive_path: Path) -> None:
    """Crash-safe full VCTK 0.92 download + atomic resumable extraction of *_mic2.flac."""
    print("[3/3] Ensuring full VCTK 0.92 archive (~11.7 GB) and extracting *_mic2.flac...")
    download_file_resumable(VCTK_URL, archive_path, desc="VCTK-Corpus-0.92.zip", use_aria2=True)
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
            tmp = dst.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                f.write(zf.read(info))
            os.replace(tmp, dst)
            extracted += 1
    print(f"  Done full VCTK mic2: {extracted} extracted, {skipped} already existed.")


def main():
    parser = argparse.ArgumentParser(description="Resumable downloader for binaural raw assets.")
    parser.add_argument("--raw_root", type=str, default=r"D:\project\dalunwen\binaural_data\raw")
    parser.add_argument("--full", action="store_true", help="Download full 94 HUTUBS + 5 SPIB + full VCTK 0.92 mic2.")
    parser.add_argument("--num_speakers", type=int, default=12)
    parser.add_argument("--utts_per_speaker", type=int, default=25)
    parser.add_argument("--num_hrir", type=int, default=12)
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    marker = raw_root / (".stage1_full_done" if args.full else ".stage1_subset_done")
    if marker.exists():
        print(f"Stage 1 already marked complete ({marker}), skipping download.")
        return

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

    marker.write_text("done\n", encoding="utf-8")
    print(f"\nAll raw assets verified and ready in: {raw_root}")


if __name__ == "__main__":
    main()
