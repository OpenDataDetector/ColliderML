"""Compiled MadGraph processes, downloaded instead of built.

The MadGraph Init stage of an NLO channel compiles the process and builds its
integration grids: minutes for ttbar without extra jets, hours for ttbar with
up to two extra jets (FxFx merging). :file:`pipeline_config.yaml` lists, per
channel, a process compiled in the pinned sim image (see
:class:`~colliderml.simulate.config.MadGraphProcess`). :func:`use_prebuilt_process`
downloads it once into the cache, checks its sha256, puts it where the MadGraph
Generation stage looks for it and drops the Init stage from the run. When the
download fails, or the run uses another sim image or a changed init config, the
Init stage runs as before.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from colliderml.simulate.config import MadGraphProcess

#: Stage identifier of the stage a compiled process replaces.
INIT_STAGE = "madgraph_init"


def file_sha256(path: Path) -> str:
    """Hex sha256 of a file, read in 1 MB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def process_destination(init_config: Path, output_dir: Path) -> Path:
    """Host path at which the Generation stage expects ``madgraph_process.tgz``.

    The stages write it to ``<output_base_dir>/<campaign>/<dataset>/<version>/``
    in the container, and ``output_base_dir`` is ``/output``, the mounted output
    directory.

    Raises:
        ValueError: If the init config does not write under ``/output``.
    """
    with open(init_config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    base = str((cfg.get("common") or {}).get("output_base_dir", ""))
    if base.rstrip("/") != "/output":
        raise ValueError(f"{init_config}: output_base_dir is {base!r}, not /output")
    return output_dir / str(cfg["campaign"]) / str(cfg["dataset"]) / str(cfg["version"]) / "madgraph_process.tgz"


def download_process(process: MadGraphProcess, cache_dir: Path, *, quiet: bool = False) -> Path:
    """Return the cached process file, downloading and checking it if needed.

    The file is kept as ``<cache_dir>/<sha256>.tgz``. A partial or corrupt
    download never takes that name.

    Raises:
        OSError: If the download fails.
        ValueError: If the downloaded file has another checksum.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{process.sha256}.tgz"
    if target.is_file() and file_sha256(target) == process.sha256:
        return target
    part = cache_dir / f"{process.sha256}.tgz.part{os.getpid()}"
    if not quiet:
        print(f"Downloading the compiled MadGraph process ({process.size_mb:.0f} MB) from {process.url}", flush=True)
    try:
        with urllib.request.urlopen(process.url, timeout=60) as response, open(part, "wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
        got = file_sha256(part)
        if got != process.sha256:
            raise ValueError(f"{process.url} has sha256 {got}, expected {process.sha256}")
        part.replace(target)
    finally:
        if part.exists():
            part.unlink()
    return target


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
    init_config = prod_root / process.init_config
    if not init_config.is_file() or file_sha256(init_config) != process.init_config_sha256:
        return manifest, f"{process.init_config} differs from the one the process was built from"
    try:
        destination = process_destination(init_config, output_dir)
        cached = download_process(process, cache_dir, quiet=quiet)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination.unlink()
        try:
            os.link(cached, destination)
        except OSError:
            shutil.copyfile(cached, destination)
    except (OSError, ValueError, KeyError) as exc:
        print(f"warning: could not use the compiled MadGraph process: {exc}", file=sys.stderr)
        return manifest, "the compiled process could not be downloaded"
    return [stage for stage in manifest if stage["stage"] != INIT_STAGE], None


__all__ = ["download_process", "file_sha256", "process_destination", "use_prebuilt_process"]
