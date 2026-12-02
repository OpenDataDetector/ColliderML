"""Compiled MadGraph processes, downloaded instead of built.

The MadGraph Init stage of an NLO channel compiles the process and builds its
integration grids: minutes for ttbar without extra jets, hours for ttbar with
up to two extra jets (FxFx merging). :file:`pipeline_config.yaml` lists, per
channel, a process compiled in the pinned sim image (see
:class:`~colliderml.simulate.config.MadGraphProcess`). :func:`choose_process`
downloads it once into the cache and checks its size and sha256, and
:func:`place_prebuilt` puts it where the MadGraph Generation stage looks for it
and drops the Init stage from the run.

When the download fails, or the run uses another sim image, a changed init
config or changed build scripts, :func:`choose_process` decides what runs
instead: by default the simple process (NLO ttbar without extra jets, about 5
minutes to compile), or with ``madgraph_process="compile"`` the FxFx process,
compiled in the run.
"""

from __future__ import annotations

import gzip
import hashlib
import http.client
import os
import shutil
import stat
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from dataclasses import dataclass, replace
from typing import Dict, List, Mapping, Optional, Tuple

import yaml

from colliderml.simulate.config import MadGraphProcess

#: Stage identifier of the stage a compiled process replaces.
INIT_STAGE = "madgraph_init"

_BLOCK = 1 << 20


def display_url(url: str) -> str:
    """``url`` without user name, password, query and fragment, for messages and metadata."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
        return urllib.parse.urlunsplit((parts.scheme, host, parts.path, "", ""))
    except ValueError:
        return "<unparsable URL>"


def _describe_failure(exc: BaseException) -> str:
    """A download error without file names or URLs (they can carry credentials)."""
    import urllib.error

    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    if isinstance(exc, urllib.error.URLError):
        inner = exc.reason
        if isinstance(inner, OSError):
            return _describe_failure(inner)
        return f"URLError: {type(inner).__name__}" if not isinstance(inner, str) else "URLError"
    if isinstance(exc, OSError):
        return f"{type(exc).__name__}: {exc.strerror}" if exc.strerror else type(exc).__name__
    if isinstance(exc, ValueError):
        # our own size and checksum messages, which use display_url
        return str(exc)
    return type(exc).__name__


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
            f"Downloading the compiled MadGraph process ({process.size / 1e6:.0f} MB) from {display_url(process.url)}",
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
                    raise ValueError(f"{display_url(process.url)} is larger than the expected {process.size} bytes")
                digest.update(block)
                out.write(block)
        if received != process.size or digest.hexdigest() != process.sha256:
            raise ValueError(
                f"{display_url(process.url)} gave {received} bytes with sha256 {digest.hexdigest()}, "
                f"expected {process.size} bytes with sha256 {process.sha256}"
            )
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return target


class UnsafeOutputError(RuntimeError):
    """The output directory cannot take the compiled process safely."""


def _place(cached: Path, destination: Path, output_dir: Path, sha256: str) -> None:
    """Put ``cached`` at ``destination`` without following links under ``output_dir``.

    Each directory between ``output_dir`` and ``destination`` is opened
    relative to its parent with ``O_NOFOLLOW``, so a symbolic link there is an
    error and cannot redirect the write. The file is linked (or copied) to a
    new name in the final directory and renamed over ``destination``; a link
    at ``destination`` is replaced, not written through. A different
    process already at ``destination`` (from another run in the same output
    directory) is left alone and is an error.

    Raises:
        UnsafeOutputError: For a linked directory or another process in place.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fds = [os.open(output_dir, flags)]
    try:
        for part in destination.relative_to(output_dir).parts[:-1]:
            try:
                os.mkdir(part, dir_fd=fds[-1])
            except FileExistsError:
                pass
            try:
                fds.append(os.open(part, flags, dir_fd=fds[-1]))
            except OSError as exc:
                raise UnsafeOutputError(
                    f"{output_dir}: {part} is not a plain directory ({exc.strerror}); "
                    "choose another output directory"
                ) from exc
        directory = fds[-1]
        name = destination.name
        try:
            existing = os.stat(name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            existing = None
        if existing is not None and not stat.S_ISLNK(existing.st_mode):
            here = os.stat(cached)
            if (existing.st_dev, existing.st_ino) == (here.st_dev, here.st_ino):
                return
            if existing.st_size == here.st_size and file_sha256(destination) == sha256:
                return
            raise UnsafeOutputError(
                f"{destination} holds another MadGraph process (from another run in this "
                "output directory); choose a new output directory"
            )
        tmp = f".madgraph_process.{os.getpid()}.{os.urandom(4).hex()}.tgz"
        try:
            try:
                os.link(cached, tmp, dst_dir_fd=directory)
            except OSError:
                out_fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                                 0o644, dir_fd=directory)
                with os.fdopen(out_fd, "wb") as out, open(cached, "rb") as src:
                    shutil.copyfileobj(src, out, _BLOCK)
            os.replace(tmp, name, src_dir_fd=directory, dst_dir_fd=directory)
        finally:
            try:
                os.unlink(tmp, dir_fd=directory)
            except FileNotFoundError:
                pass
    finally:
        for fd in fds:
            os.close(fd)


def _inputs_match(process: MadGraphProcess, prod_root: Path) -> Optional[str]:
    """``None`` if the checkout has the files the process was built from, else which differs."""
    expected = {process.init_config: process.init_config_sha256, **process.build_inputs}
    for rel, sha in expected.items():
        path = prod_root / rel
        if not path.is_file() or file_sha256(path) != sha:
            return f"{rel} differs from the one the process was built with"
    return None


#: Values of ``simulate(madgraph_process=...)`` and ``--madgraph-process``.
MADGRAPH_PROCESS_MODES = ("auto", "compile", "simple")

#: Environment variable for ``madgraph_process`` when the call gives none.
ENV_MADGRAPH_PROCESS = "COLLIDERML_MADGRAPH_PROCESS"

#: Environment variable with another download location of the compiled process
#: (for example a ``file://`` URL of a copy fetched on another machine).
ENV_MADGRAPH_URL = "COLLIDERML_MADGRAPH_URL"

#: The ttbar process of the released samples: NLO with up to two extra jets, FxFx merged.
FXFX = "fxfx"

#: NLO without extra jets (the ttbar process of colliderml 0.5.0), compiled in the run.
SIMPLE = "simple"

#: The MadGraph config of a pipeline checkout that is not the pinned FxFx one, compiled in the run.
CUSTOM = "custom"

#: Stage configs of the simple process: ``<name>_simple.yaml`` next to each of these.
SIMPLE_STAGES = (INIT_STAGE, "madgraph_generation")


@dataclass(frozen=True)
class MadGraphChoice:
    """Which MadGraph process a run uses, and why.

    Attributes:
        process: :data:`FXFX`, :data:`SIMPLE`, or :data:`CUSTOM` when the
            run compiles an init config of the checkout that is not the
            pinned FxFx one.
        prebuilt: ``True`` when the compiled FxFx process is downloaded and
            the MadGraph Init stage is skipped.
        reason: Why the compiled FxFx process is not used (``None`` when it is).
        cached: The downloaded process file (prebuilt only).
        destination: Where the Generation stage expects it (prebuilt only).
    """

    process: str
    prebuilt: bool
    reason: Optional[str] = None
    cached: Optional[Path] = None
    destination: Optional[Path] = None

    def metadata(self) -> Dict[str, object]:
        """The fields written to ``run_metadata.json``."""
        return {"process": self.process, "prebuilt": self.prebuilt, "reason": self.reason}


def resolve_mode(mode: Optional[str], environ: Optional[Mapping[str, str]] = None) -> str:
    """``mode``, else :data:`ENV_MADGRAPH_PROCESS`, else ``"auto"``, checked.

    Raises:
        ValueError: For a value not in :data:`MADGRAPH_PROCESS_MODES`.
    """
    env = os.environ if environ is None else environ
    value = mode if mode is not None else (env.get(ENV_MADGRAPH_PROCESS) or "auto")
    value = str(value).strip().lower()
    if value not in MADGRAPH_PROCESS_MODES:
        source = "madgraph_process" if mode is not None else ENV_MADGRAPH_PROCESS
        raise ValueError(f"{source} must be one of {', '.join(MADGRAPH_PROCESS_MODES)}, got {value!r}.")
    return value


def _prebuilt_problem(
    process: Optional[MadGraphProcess], channel: str, sim_image: str, pinned_sim_image: str, prod_root: Path
) -> Optional[str]:
    """Why the compiled process cannot be used, before any download (``None`` if it can)."""
    if process is None:
        return f"no compiled process is published for {channel}"
    if sim_image != pinned_sim_image:
        return "the run uses another sim image than the one the process was built in"
    return _inputs_match(process, prod_root)


def choose_process(
    manifest: List[Dict[str, str]],
    *,
    mode: str,
    try_prebuilt: bool,
    channel: str,
    processes: Dict[str, MadGraphProcess],
    prod_root: Path,
    output_dir: Path,
    cache_dir: Path,
    sim_image: str,
    pinned_sim_image: str,
    url: Optional[str] = None,
    quiet: bool = False,
) -> Optional[MadGraphChoice]:
    """Decide which MadGraph process the run uses, downloading the compiled one if it applies.

    ``mode`` (see :func:`resolve_mode`):

    - ``"auto"``: the compiled FxFx process; if it cannot be used, the
      simple process.
    - ``"compile"``: the compiled FxFx process; if it cannot be used, the
      FxFx process is compiled in the run (hours).
    - ``"simple"``: always the simple process.

    ``try_prebuilt=False`` (``prebuilt_madgraph=False``) skips the download;
    with ``"auto"`` the FxFx process is then compiled, as in 0.5.1.

    Nothing is written to ``output_dir`` here: :func:`place_prebuilt` puts the
    process in place once the run is reserved.

    Args:
        manifest: Stage manifest of the run.
        mode: ``"auto"``, ``"compile"`` or ``"simple"``.
        try_prebuilt: Try the compiled process at all.
        channel: Physics channel of the run.
        processes: ``madgraph_processes`` of the pipeline config.
        prod_root: Production checkout of the run.
        output_dir: Output directory of the run.
        cache_dir: Where downloaded processes are kept.
        sim_image: Sim image of the run.
        pinned_sim_image: Sim image the processes were built in.
        url: Download location instead of the pinned one; the file is still
            checked against the pinned size and sha256.
        quiet: Suppress the download message.

    Returns:
        ``None`` for a channel without a MadGraph Init stage, else the
        :class:`MadGraphChoice`.

    Raises:
        ValueError: For an unknown ``mode``.
    """
    if mode not in MADGRAPH_PROCESS_MODES:
        raise ValueError(f"mode must be one of {', '.join(MADGRAPH_PROCESS_MODES)}, got {mode!r}")
    if not any(stage["stage"] == INIT_STAGE for stage in manifest):
        return None
    if mode == "simple":
        return MadGraphChoice(SIMPLE, False, "the simple process was requested")
    # (the label of the simple configs is checked by simple_manifest)
    process = processes.get(channel)
    if not try_prebuilt:
        reason: Optional[str] = "the download of the compiled process is turned off"
    else:
        reason = _prebuilt_problem(process, channel, sim_image, pinned_sim_image, prod_root)
    if reason is None and process is not None:
        if url:
            process = replace(process, url=url)
        try:
            destination = process_destination(prod_root / process.init_config, output_dir)
            reason = _generation_reads_elsewhere(manifest, prod_root, output_dir, destination)
            if reason is None:
                cached = download_process(process, cache_dir, quiet=quiet)
        except (OSError, ValueError, KeyError, http.client.HTTPException) as exc:
            reason = f"the download from {display_url(process.url)} failed ({_describe_failure(exc)})"
        if reason is None:
            return MadGraphChoice(FXFX, True, None, cached, destination)
    if mode == "compile" or not try_prebuilt:
        return MadGraphChoice(_compiled_label(manifest, process, prod_root), False, reason)
    return MadGraphChoice(SIMPLE, False, reason)


def _stage_config(manifest: List[Dict[str, str]], stage_id: str) -> Optional[str]:
    for stage in manifest:
        if stage["stage"] == stage_id:
            return stage["config_path"]
    return None


def _generation_reads_elsewhere(
    manifest: List[Dict[str, str]], prod_root: Path, output_dir: Path, destination: Path
) -> Optional[str]:
    """``None`` if the Generation stage reads the process from ``destination``, else why not."""
    generation = _stage_config(manifest, "madgraph_generation")
    if generation is None:
        return None
    try:
        source = process_destination(_host_config(generation, prod_root, output_dir), output_dir)
    except (OSError, ValueError, KeyError) as exc:
        return f"the generation config does not say where it reads the process ({exc})"
    if source != destination:
        return "the generation config reads the process from another directory than the init config writes it"
    return None


def check_process_paths(manifest: List[Dict[str, str]], prod_root: Path, output_dir: Path) -> None:
    """Stop if the Generation stage would read the process from another directory than Init writes.

    Raises:
        ValueError: If the two stage configs name different process directories.
    """
    init = _stage_config(manifest, INIT_STAGE)
    if init is None:
        return
    destination = process_destination(_host_config(init, prod_root, output_dir), output_dir)
    generation = _stage_config(manifest, "madgraph_generation")
    if generation is None:
        return
    source = process_destination(_host_config(generation, prod_root, output_dir), output_dir)
    if source != destination:
        raise ValueError(
            f"MadGraph Init writes the process to {destination} but MadGraph Generation reads "
            f"{source}: the init and generation configs of this checkout do not match."
        )


def _host_config(config_path: str, prod_root: Path, output_dir: Path) -> Path:
    """Host path of a stage config: under ``output_dir`` for a per-run config (``/output/...``)."""
    if config_path.startswith("/output/"):
        return output_dir / config_path[len("/output/"):]
    return prod_root / config_path


def _compiled_label(
    manifest: List[Dict[str, str]], process: Optional[MadGraphProcess], prod_root: Path
) -> str:
    """:data:`FXFX` if the init config the run compiles is the pinned FxFx one, else :data:`CUSTOM`."""
    init = _stage_config(manifest, INIT_STAGE)
    if process is None or init is None or init != process.init_config:
        return CUSTOM
    path = prod_root / init
    if not path.is_file() or file_sha256(path) != process.init_config_sha256:
        return CUSTOM
    return FXFX


def simple_manifest(manifest: List[Dict[str, str]], prod_root: Path) -> List[Dict[str, str]]:
    """The manifest with the MadGraph stages on the configs of the simple process.

    Raises:
        FileNotFoundError: If the production checkout has no simple-process
            config (``pipeline-v0.3.2`` and older).
    """
    new = []
    for stage in manifest:
        stage = dict(stage)
        if stage["stage"] in SIMPLE_STAGES:
            path = Path(stage["config_path"])
            simple = path.with_name(f"{path.stem}_simple{path.suffix}")
            if not (prod_root / simple).is_file():
                raise FileNotFoundError(
                    f"{prod_root / simple} not found: this colliderml-production checkout has no "
                    "simple MadGraph process (pipeline-v0.3.3 or later has). Use "
                    "madgraph_process='compile' to compile the full process instead."
                )
            if stage["stage"] == INIT_STAGE:
                _check_simple_definition(prod_root / simple)
            stage["config_path"] = str(simple)
        new.append(stage)
    return new


#: The process definition of the simple init config of pipeline-v0.3.3.
SIMPLE_GENERATE_COMMAND = "generate p p > t t~ [QCD]"


def _check_simple_definition(path: Path) -> None:
    """Stop if a checkout's simple init config defines another process than NLO ttbar without jets."""
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    command = " ".join(str(cfg.get("mg_generate_command", "")).split())
    if command != SIMPLE_GENERATE_COMMAND:
        raise ValueError(
            f"{path} defines {command!r}, not the simple process {SIMPLE_GENERATE_COMMAND!r}. "
            "Use madgraph_process='compile' to run this checkout's own MadGraph config."
        )


def place_prebuilt(
    manifest: List[Dict[str, str]], choice: MadGraphChoice, output_dir: Path
) -> List[Dict[str, str]]:
    """Put the downloaded process where the Generation stage reads it; drop the Init stage.

    Raises:
        UnsafeOutputError: For a linked directory or another process in place.
        OSError: If the file cannot be written into ``output_dir``.
    """
    if not choice.prebuilt or choice.cached is None or choice.destination is None:
        raise ValueError("place_prebuilt needs a prebuilt choice")
    # the cached file is named by its checked sha256
    _place(choice.cached, choice.destination, output_dir, choice.cached.stem)
    return [stage for stage in manifest if stage["stage"] != INIT_STAGE]


def choice_message(choice: MadGraphChoice) -> Optional[str]:
    """The warning printed at the start of a run that does not use the compiled process.

    ``None`` when the compiled process is used or the simple one was asked for.
    """
    if choice.prebuilt or choice.reason == "the simple process was requested":
        return None
    if choice.process == SIMPLE:
        return (
            f"warning: the compiled FxFx ttbar MadGraph process cannot be used: {choice.reason}.\n"
            "  This run uses the simple process instead: p p > t t~ at NLO without extra jets,\n"
            "  compiled in the run (about 5 minutes). Its events have fewer tracks: about 46 per\n"
            "  event against 53 with the FxFx process in our tests, and 62 in the released samples.\n"
            "  To compile the FxFx process instead (hours), use madgraph_process=\"compile\",\n"
            f"  --madgraph-process compile or {ENV_MADGRAPH_PROCESS}=compile."
        )
    if choice.process == CUSTOM:
        return (
            f"warning: compiling the MadGraph process of this pipeline checkout: {choice.reason}.\n"
            "  Its init config is not the FxFx one the library pins, so the run is recorded as\n"
            "  madgraph_process='custom'. The FxFx process takes hours to compile."
        )
    return (
        f"warning: compiling the FxFx ttbar MadGraph process in this run: {choice.reason}.\n"
        "  This takes hours (13 h for one of the released campaigns) before the first event.\n"
        "  The simple process (NLO without extra jets) compiles in about 5 minutes:\n"
        f"  madgraph_process=\"simple\", --madgraph-process simple or {ENV_MADGRAPH_PROCESS}=simple."
    )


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
    """The 0.5.1 interface: the compiled process if it applies, else the Init stage stays.

    Returns ``(manifest without the Init stage, None)`` when the compiled
    process is in place, else ``(manifest, reason)``; ``(manifest, None)``
    for a channel without an Init stage. Kept for callers of 0.5.1; new code
    uses :func:`choose_process` and :func:`place_prebuilt`.
    """
    choice = choose_process(
        manifest, mode="compile", try_prebuilt=True, channel=channel, processes=processes,
        prod_root=prod_root, output_dir=output_dir, cache_dir=cache_dir, sim_image=sim_image,
        pinned_sim_image=pinned_sim_image, quiet=quiet,
    )
    if choice is None:
        return manifest, None
    if choice.prebuilt:
        try:
            return place_prebuilt(manifest, choice, output_dir), None
        except UnsafeOutputError:
            raise
        except OSError as exc:
            return manifest, f"the compiled process could not be put in place ({type(exc).__name__})"
    return manifest, choice.reason


def count_hepmc_events(path: Path) -> int:
    """Number of events (``E`` lines) in a HepMC3 ASCII file, gzipped or not."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as fh:
        return sum(1 for line in fh if line.startswith(b"E "))


__all__ = [
    "ENV_MADGRAPH_PROCESS",
    "CUSTOM",
    "ENV_MADGRAPH_URL",
    "FXFX",
    "MADGRAPH_PROCESS_MODES",
    "MadGraphChoice",
    "SIMPLE",
    "UnsafeOutputError",
    "check_process_paths",
    "choice_message",
    "choose_process",
    "count_hepmc_events",
    "display_url",
    "download_process",
    "file_sha256",
    "place_prebuilt",
    "process_destination",
    "resolve_mode",
    "simple_manifest",
    "use_prebuilt_process",
]
