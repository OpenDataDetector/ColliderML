"""Compiled MadGraph processes, downloaded instead of built.

The MadGraph Init stage of an NLO channel compiles the process and builds its
integration grids: minutes for ttbar without extra jets, hours for ttbar with
up to two extra jets (FxFx merging). :file:`pipeline_config.yaml` lists, per
channel, a process compiled in the pinned sim image (see
:class:`~colliderml.simulate.config.MadGraphProcess`). :func:`use_prebuilt_process`
downloads it once into the cache, checks its size and sha256, puts it where the
MadGraph Generation stage looks for it and drops the Init stage from the run.
When the download fails, or the run uses another sim image, a changed init
config or changed build scripts, the Init stage runs as before.
"""

from __future__ import annotations

import gzip
import hashlib
import http.client
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from colliderml.simulate.config import MadGraphProcess

#: Stage identifier of the stage a compiled process replaces.
INIT_STAGE = "madgraph_init"

_BLOCK = 1 << 20


def file_sha256(path: Path) -> str:
    """Hex sha256 of a file, read in 1 MB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def process_destination(init_config: Path, output_dir: Path) -> Path:
    """Host path at which the Generation stage expects ``madgraph_process.tgz``.

    The stages write it to ``<output_base_dir>/<campaign>/<dataset>/<version>/``
    in the container, and ``output_base_dir`` is ``/output``, the mounted output
    directory.

    Raises:
        ValueError: If the init config does not write under ``/output``, or a
            name in it is not a plain directory name.
    """
    with open(init_config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    base = str((cfg.get("common") or {}).get("output_base_dir", ""))
    if base.rstrip("/") != "/output":
        raise ValueError(f"{init_config}: output_base_dir is {base!r}, not /output")
    parts = [str(cfg["campaign"]), str(cfg["dataset"]), str(cfg["version"])]
    for part in parts:
        if part in ("", ".", "..") or "/" in part or "\0" in part:
            raise ValueError(f"{init_config}: {part!r} is not a plain directory name")
    return output_dir.joinpath(*parts, "madgraph_process.tgz")


def download_process(process: MadGraphProcess, cache_dir: Path, *, quiet: bool = False) -> Path:
    """Return the cached process file, downloading and checking it if needed.

    The file is kept as ``<cache_dir>/<sha256>.tgz``. Each download goes to a
    temporary file of its own, is checked for size and sha256 while it is read,
    and only then takes that name, so concurrent runs never share a partial
    file.

    Raises:
        OSError: If the download fails.
        http.client.HTTPException: If the transfer breaks off.
        ValueError: If the file is larger than expected or has another checksum.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{process.sha256}.tgz"
    if target.is_file() and not target.is_symlink() and file_sha256(target) == process.sha256:
        return target
    if not quiet:
        print(
            f"Downloading the compiled MadGraph process ({process.size / 1e6:.0f} MB) from {process.url}",
            flush=True,
        )
    fd, tmp_name = tempfile.mkstemp(dir=cache_dir, prefix=f".{process.sha256}.", suffix=".part")
    tmp = Path(tmp_name)
    try:
        digest = hashlib.sha256()
        received = 0
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(process.url, timeout=60) as response:
            while True:
                block = response.read(_BLOCK)
                if not block:
                    break
                received += len(block)
                if received > process.size:
                    raise ValueError(f"{process.url} is larger than the expected {process.size} bytes")
                digest.update(block)
                out.write(block)
        if received != process.size or digest.hexdigest() != process.sha256:
            raise ValueError(
                f"{process.url} gave {received} bytes with sha256 {digest.hexdigest()}, "
                f"expected {process.size} bytes with sha256 {process.sha256}"
            )
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return target


def _place(cached: Path, destination: Path, output_dir: Path) -> None:
    """Put ``cached`` at ``destination`` without following links under ``output_dir``.

    The directories between ``output_dir`` and ``destination`` are created
    when missing and must not be symbolic links. The file is linked (or
    copied) to a new name in the destination directory and renamed over
    ``destination``, which replaces whatever is there, a link included,
    without writing through it.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    current = output_dir
    for part in destination.relative_to(output_dir).parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"{current} is a symbolic link")
        current.mkdir(exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=destination.parent, prefix=".madgraph_process.", suffix=".tgz")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.unlink()
        try:
            os.link(cached, tmp)
        except OSError:
            shutil.copyfile(cached, tmp)
        os.replace(tmp, destination)
    finally:
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink()


def _inputs_match(process: MadGraphProcess, prod_root: Path) -> Optional[str]:
    """``None`` if the checkout has the files the process was built from, else which differs."""
    expected = {process.init_config: process.init_config_sha256, **process.build_inputs}
    for rel, sha in expected.items():
        path = prod_root / rel
        if not path.is_file() or file_sha256(path) != sha:
            return f"{rel} differs from the one the process was built with"
    return None


def use_prebuilt_process(
    manifest: List[Dict[str, str]],
    *,
    channel: str,
    processes: Dict[str, MadGraphProcess],
    prod_root: Path,
    output_dir: Path,
    cache_dir: Path,
    sim_image: str,
    pinned_sim_image: str,
    quiet: bool = False,
) -> Tuple[List[Dict[str, str]], Optional[str]]:
    """Replace the MadGraph Init stage by the compiled process, where one applies.

    Args:
        manifest: Stage manifest (before or after the per-run configs).
        channel: Physics channel of the run.
        processes: ``madgraph_processes`` of the pipeline config.
        prod_root: Production checkout of the run.
        output_dir: Output directory of the run.
        cache_dir: Where downloaded processes are kept.
        sim_image: Sim image of the run.
        pinned_sim_image: Sim image the processes were built in.
        quiet: Suppress messages.

    Returns:
        ``(manifest, reason)``: the manifest without the Init stage and
        ``None`` if the compiled process is in place; otherwise the manifest
        unchanged and the reason the Init stage still runs (``None`` when the
        channel has no Init stage).
    """
    if not any(stage["stage"] == INIT_STAGE for stage in manifest):
        return manifest, None
    process = processes.get(channel)
    if process is None:
        return manifest, f"no compiled process is published for {channel}"
    if sim_image != pinned_sim_image:
        return manifest, "the run uses another sim image than the one the process was built in"
    mismatch = _inputs_match(process, prod_root)
    if mismatch:
        return manifest, mismatch
    try:
        destination = process_destination(prod_root / process.init_config, output_dir)
        cached = download_process(process, cache_dir, quiet=quiet)
        _place(cached, destination, output_dir)
    except (OSError, ValueError, KeyError, http.client.HTTPException) as exc:
        print(f"warning: could not use the compiled MadGraph process: {exc}", file=sys.stderr)
        return manifest, "the compiled process could not be downloaded or put in place"
    return [stage for stage in manifest if stage["stage"] != INIT_STAGE], None


def count_hepmc_events(path: Path) -> int:
    """Number of events (``E`` lines) in a HepMC3 ASCII file, gzipped or not."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as fh:
        return sum(1 for line in fh if line.startswith(b"E "))


__all__ = [
    "count_hepmc_events",
    "download_process",
    "file_sha256",
    "process_destination",
    "use_prebuilt_process",
]
