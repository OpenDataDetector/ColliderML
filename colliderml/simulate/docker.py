"""Container runtime management for local simulation.

This module wraps ``docker``, ``podman`` or ``podman-hpc`` (whichever is
installed) and runs each pipeline stage inside a container. Two images are
involved: the *sim* image (generation, Geant4, ACTS tracking, packaging) and the
*reco* image (calorimeter digitisation and Pandora particle flow).

The pipeline scripts, stage configs and the in-container environment setup all
live in the companion :mod:`colliderml-production` repository, not in the
public library. :func:`clone_colliderml_production` fetches that repo at the
pinned git ref into a user-visible cache directory the first time it is
needed; subsequent runs reuse the clone. The clone is then mounted inside the
container as ``/workspace``.

The pinned ref and the image names come from
:mod:`colliderml.simulate.config` (:file:`pipeline_config.yaml`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from colliderml.simulate.config import ENV_OVERRIDES, load_pipeline_config

_PINNED = load_pipeline_config(environ={})

#: Pinned sim image (generation, Geant4, ACTS tracking, packaging), as shipped
#: in the package. The functions below resolve their default at call time, so
#: ``COLLIDERML_SIM_IMAGE`` applies; override per call with ``image=...``.
DEFAULT_IMAGE = _PINNED.sim_image

#: Pinned reco image (calorimeter digitisation and Pandora), as shipped;
#: ``COLLIDERML_RECO_IMAGE`` or ``reco_image=...`` override it.
DEFAULT_RECO_IMAGE = _PINNED.reco_image

#: Git repository that houses the simulation pipeline scripts and configs.
COLLIDERML_PRODUCTION_REPO = _PINNED.production_repo

#: Pinned ref of that repository, bumped together with the images in
#: :file:`pipeline_config.yaml` when a new pipeline release is cut.
COLLIDERML_PRODUCTION_REF = _PINNED.production_ref

#: Environment variable override for the pinned ref (useful for testing
#: against an in-flight branch of the production repo).
COLLIDERML_PRODUCTION_REF_ENV = ENV_OVERRIDES["production_ref"]

#: Runtimes probed by :func:`get_container_runtime`, in order of preference.
#: ``podman-hpc`` comes before ``podman``: where the wrapper is installed,
#: plain ``podman`` is on ``$PATH`` too but does not see the migrated images.
SUPPORTED_RUNTIMES = ("docker", "podman-hpc", "podman")

#: Script in the production repo that sets up a stage's environment in the
#: container; takes the stage's image kind (``sim`` or ``reco``).
STAGE_ENV_SCRIPT = "scripts/cli/docker_stage_env.sh"

#: Script in the production repo that records wall time and peak memory of a
#: stage in ``<output>/pipeline_timing.csv``.
STAGE_TIMER_SCRIPT = "scripts/cli/stage_timer.py"


#: Environment variable naming a directory for Podman's image store. When set,
#: every Podman command gets ``--root <dir>/storage --runroot <dir>/run``, so the
#: images can live on a local disk (``/tmp`` on CERN lxplus) without a
#: storage.conf. Not used for Docker or ``podman-hpc``.
CONTAINER_STORAGE_ENV = "COLLIDERML_CONTAINER_STORAGE"


class ContainerRuntimeError(RuntimeError):
    """Raised when neither docker nor podman is available/usable."""


@dataclass(frozen=True)
class RuntimeSettings:
    """Extra arguments a container runtime needs on this host.

    Attributes:
        global_args: Options placed between the runtime binary and its
            subcommand (``podman --root ... run``). Used by every command, so
            ``pull``, ``image exists`` and ``run`` see the same image store.
        run_args: Options added to ``run``.
        notes: One line per setting, saying why it was chosen.
    """

    global_args: Tuple[str, ...] = ()
    run_args: Tuple[str, ...] = ()
    notes: Tuple[str, ...] = ()


def _is_truthy(value: object) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes")


def detect_runtime_settings(
    runtime: str,
    *,
    version_text: str = "",
    info: Optional[Mapping[str, object]] = None,
    tun_usable: bool = True,
    selinux_enforcing: bool = False,
    storage_dir: Optional[str] = None,
) -> RuntimeSettings:
    """Choose the Podman options a host needs, from what was probed on it.

    This is the decision logic of :func:`runtime_settings`, kept free of side
    effects so it can be tested for each kind of host. Docker gets no extra
    options. For Podman (also when it is installed as ``docker``):

    * SELinux enabled: ``--security-opt label=disable``. Otherwise the
      container may not read the mounted pipeline checkout and output
      directory, and relabelling them (``:z``) would change the user's files.
    * Rootless without a usable ``/dev/net/tun``: ``--network host``. The
      default rootless networks (pasta, slirp4netns) need the tun device, and
      the first stage downloads the Geant4 data.
    * Rootless without a subordinate UID range (no ``/etc/subuid`` entry):
      ``--storage-opt <driver>.ignore_chown_errors=true``, unless the image
      store already has it. Images with files of several owners do not unpack
      otherwise. The options the store already has are passed along, because
      ``--storage-opt`` replaces them.
    * ``storage_dir`` (from ``$COLLIDERML_CONTAINER_STORAGE``): ``--root`` and
      ``--runroot`` under it, with the driver options of the configured store.

    ``podman-hpc`` manages its own image store, so it only gets the ``run``
    options.

    Args:
        runtime: Runtime binary (name or path).
        version_text: Output of ``<runtime> --version``.
        info: Parsed ``<runtime> info --format json`` (Podman only) of the
            configured store, read without ``--root``.
        tun_usable: Whether ``/dev/net/tun`` can be opened on this host.
        selinux_enforcing: Whether SELinux is enforcing on this host (used when
            ``info`` does not say).
        storage_dir: Directory for the image store, or ``None``.

    Returns:
        The :class:`RuntimeSettings` to use.
    """
    name = Path(runtime).name
    podman = name in ("podman", "podman-hpc") or "podman" in version_text.lower()
    if not podman:
        return RuntimeSettings()

    info = info or {}
    host = info.get("host") if isinstance(info.get("host"), dict) else {}
    security = host.get("security") if isinstance(host.get("security"), dict) else {}
    store = info.get("store") if isinstance(info.get("store"), dict) else {}

    global_args: List[str] = []
    run_args: List[str] = []
    notes: List[str] = []

    selinux = security.get("selinuxEnabled")
    if (_is_truthy(selinux) if selinux is not None else selinux_enforcing):
        run_args += ["--security-opt", "label=disable"]
        notes.append("SELinux is enabled: --security-opt label=disable")

    rootless = _is_truthy(security.get("rootless", os.geteuid() != 0 if hasattr(os, "geteuid") else False))
    if rootless and not tun_usable:
        run_args += ["--network", "host"]
        notes.append("rootless Podman without a usable /dev/net/tun: --network host")

    id_mappings = host.get("idMappings") if isinstance(host.get("idMappings"), dict) else {}
    uidmap = id_mappings.get("uidmap") or []
    mapped = 0
    for entry in uidmap if isinstance(uidmap, list) else []:
        try:
            mapped += int(entry.get("size", 0))
        except (AttributeError, TypeError, ValueError):
            pass
    driver = str(store.get("graphDriverName") or "")
    options = store.get("graphOptions") if isinstance(store.get("graphOptions"), dict) else {}
    chown_key = f"{driver}.ignore_chown_errors"
    needs_chown = (
        name != "podman-hpc"
        and rootless
        and 0 < mapped <= 1
        and driver in ("overlay", "vfs")
        and not _is_truthy(options.get(chown_key))
    )
    relocate = name != "podman-hpc" and bool(storage_dir)
    if relocate or needs_chown:
        # --root and --storage-opt both drop the configured driver options, so the
        # ones of the configured store (read without --root) are passed explicitly.
        if relocate:
            root = Path(str(storage_dir)).expanduser()
            global_args += ["--root", str(root / "storage"), "--runroot", str(root / "run")]
            notes.append(f"image store under {root} (${CONTAINER_STORAGE_ENV})")
        for option in _storage_options(options):
            global_args += ["--storage-opt", option]
        if needs_chown:
            global_args += ["--storage-opt", f"{chown_key}=true"]
            notes.append(f"no subordinate UID range for this user: {chown_key}=true")

    return RuntimeSettings(tuple(global_args), tuple(run_args), tuple(notes))


def _storage_options(options: Mapping[str, object]) -> List[str]:
    """``key=value`` storage options from the ``graphOptions`` of ``podman info``.

    ``podman info`` reports ``<driver>.mount_program`` as a mapping with the
    ``Executable``, and the additional image stores as a list under
    ``<driver>.additionalImageStores`` (with the last one repeated under
    ``<driver>.imagestore``); those become the executable path and one
    ``<driver>.imagestore=`` option per store.
    """
    out: List[str] = []
    stores = {k: v for k, v in options.items() if k.lower().endswith(".additionalimagestores")}
    for key, value in options.items():
        driver = key.split(".", 1)[0]
        if key in stores:
            # reported as a list under this name; the option is one imagestore= per path
            key = f"{driver}.imagestore"
        elif key.lower() == f"{driver}.imagestore" and any(k.startswith(driver + ".") for k in stores):
            continue  # the scalar repeats an entry of the list
        if isinstance(value, dict):
            value = value.get("Executable") or value.get("executable")
            values = [value] if value else []
        elif isinstance(value, (list, tuple)):
            values = [v for v in value if v not in (None, "")]
        elif isinstance(value, bool):
            values = ["true" if value else "false"]
        elif value is None or value == "":
            values = []
        else:
            values = [value]
        out += [f"{key}={v}" for v in values]
    return out


def _tun_usable() -> bool:
    """Whether ``/dev/net/tun`` opens (the device node can exist without a driver)."""
    try:
        fd = os.open("/dev/net/tun", os.O_RDWR)
    except OSError:
        return False
    os.close(fd)
    return True


def _selinux_enforcing() -> bool:
    try:
        return Path("/sys/fs/selinux/enforce").read_text().strip() == "1"
    except OSError:
        return False


_SETTINGS_CACHE: Dict[Tuple[str, str], RuntimeSettings] = {}


def runtime_settings(runtime: str) -> RuntimeSettings:
    """Probe the host and the runtime once, and return the options it needs.

    Runs ``<runtime> --version`` and, for Podman, ``<runtime> info --format
    json``; see :func:`detect_runtime_settings` for the rules. The result is
    cached per runtime and ``$COLLIDERML_CONTAINER_STORAGE`` value. The
    user's containers.conf and storage.conf are never written.
    """
    storage_dir = os.environ.get(CONTAINER_STORAGE_ENV, "")
    key = (runtime, storage_dir)
    if key in _SETTINGS_CACHE:
        return _SETTINGS_CACHE[key]

    def _probe(cmd: List[str]) -> str:
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return out.stdout if out.returncode == 0 and isinstance(out.stdout, str) else ""

    version_text = _probe([runtime, "--version"])
    name = Path(runtime).name
    info: Dict[str, object] = {}
    if name in ("podman", "podman-hpc") or "podman" in version_text.lower():
        # The configured store, without --root: its options are what a relocated
        # store has to be given explicitly.
        def _info(extra: List[str]) -> Dict[str, object]:
            try:
                parsed = json.loads(_probe([runtime, *extra, "info", "--format", "json"]) or "{}")
            except ValueError:
                return {}
            return parsed if isinstance(parsed, dict) else {}

        info = _info([])
        if not info and storage_dir and name != "podman-hpc":
            # the configured store is not usable: read the host settings from the
            # relocated one (its driver options are then the defaults)
            root = Path(storage_dir).expanduser()
            info = _info(["--root", str(root / "storage"), "--runroot", str(root / "run")])
            if info:
                print(f"warning: {runtime} info failed for the configured image store; "
                      "its storage options are not passed to the one in "
                      f"${CONTAINER_STORAGE_ENV}", file=sys.stderr)
    settings = detect_runtime_settings(
        runtime,
        version_text=version_text,
        info=info,
        tun_usable=_tun_usable(),
        selinux_enforcing=_selinux_enforcing(),
        storage_dir=storage_dir or None,
    )
    if info or not (name in ("podman", "podman-hpc") or "podman" in version_text.lower()):
        _SETTINGS_CACHE[key] = settings  # a failed probe is tried again next time
    return settings


def runtime_command(runtime: str) -> List[str]:
    """``[runtime, *global options]``: the start of every command for ``runtime``."""
    return [runtime, *runtime_settings(runtime).global_args]


@dataclass(frozen=True)
class StageRun:
    """Result of a single pipeline stage invocation.

    Attributes:
        name: Human-readable stage name (for reporting).
        stage: Machine identifier.
        returncode: Exit code from the container command.
    """

    name: str
    stage: str
    returncode: int


def default_cache_root() -> Path:
    """Return the default cache directory for simulation artefacts.

    Honors ``$COLLIDERML_CACHE`` if set, otherwise falls back to
    ``~/.cache/colliderml/simulate``.
    """
    env = os.environ.get("COLLIDERML_CACHE")
    if env:
        return Path(env).expanduser().resolve() / "simulate"
    return (Path.home() / ".cache" / "colliderml" / "simulate").resolve()


def get_container_runtime() -> str:
    """Return the container runtime binary to use.

    Takes the first of :data:`SUPPORTED_RUNTIMES` on ``$PATH``: Docker,
    then ``podman-hpc`` (the Podman wrapper on HPC systems such as NERSC
    Perlmutter), then Podman.

    Returns:
        ``"docker"``, ``"podman"`` or ``"podman-hpc"``.

    Raises:
        ContainerRuntimeError: If none is installed.
    """
    for runtime in SUPPORTED_RUNTIMES:
        if shutil.which(runtime):
            return runtime
    raise ContainerRuntimeError(
        "No container runtime on PATH (looked for docker, podman-hpc, podman).\n"
        "  - Docker: https://docs.docker.com/get-docker/\n"
        "  - Podman: https://podman.io/getting-started/installation\n"
        "Runs without particle flow can also go to the backend: simulate(..., remote=True)"
    )


def check_runtime_available(runtime: Optional[str] = None) -> str:
    """Confirm the runtime daemon is actually responsive.

    Args:
        runtime: Runtime binary to probe. Auto-detected if ``None``.

    Returns:
        The runtime name.

    Raises:
        ContainerRuntimeError: If the runtime is installed but the daemon
            is not running or is unreachable.
    """
    rt = runtime or get_container_runtime()
    try:
        result = subprocess.run(
            [*runtime_command(rt), "info"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired as exc:
        raise ContainerRuntimeError(f"{rt} daemon timed out after 10s.") from exc
    if result.returncode != 0:
        raise ContainerRuntimeError(
            f"{rt} is installed but not responding.\n"
            f"stderr: {result.stderr.strip()}"
        )
    return rt


def check_image_available(image: Optional[str] = None, *, runtime: Optional[str] = None) -> bool:
    """Return ``True`` iff the container image is already present locally.

    ``image`` defaults to the pinned sim image."""
    image = image or load_pipeline_config().sim_image
    rt = runtime or get_container_runtime()
    name = Path(rt).name
    if name == "podman-hpc":
        # Images migrated to the shared read-only store run and are listed, but
        # `image exists` and `image inspect` do not find them.
        listing = subprocess.run(
            [rt, "images", "--format", "{{.Repository}}:{{.Tag}} {{.Repository}}@{{.Digest}}"],
            capture_output=True,
            text=True,
        )
        if listing.returncode == 0 and image in listing.stdout.split():
            return True
    # `image exists` is the Podman query, `image inspect` the Docker one.
    query = "inspect" if name == "docker" else "exists"
    result = subprocess.run(
        [*runtime_command(rt), "image", query, image],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def pull_image(
    image: Optional[str] = None,
    *,
    interactive: bool = True,
    runtime: Optional[str] = None,
) -> bool:
    """Ensure the container image is available locally, pulling if needed.

    The images are large (about 6 GB for the sim image and 27 GB for the
    reco image once unpacked), so we ask before starting a fresh pull. Pass
    ``interactive=False`` for CI or scripted callers.

    Args:
        image: Image reference (``<registry>/<repo>:<tag>``). Defaults to
            the pinned sim image.
        interactive: If ``True`` and ``stdin`` is a tty, prompt before
            downloading.
        runtime: Runtime to use; auto-detected if ``None``.

    Returns:
        ``True`` if the image is now available, ``False`` if the user
        declined the interactive prompt.
    """
    image = image or load_pipeline_config().sim_image
    rt = runtime or get_container_runtime()
    if check_image_available(image, runtime=rt):
        return True
    if interactive and sys.stdin.isatty():
        print(f"\nContainer image {image} is not present locally.")
        print("The images are large: about 6 GB (sim) and 27 GB (reco) on disk once unpacked.")
        try:
            response = input("Continue? [Y/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.")
            return False
        if response in ("n", "no"):
            print("Aborted.")
            return False
    print(f"Pulling {image} via {rt}...")
    result = subprocess.run([*runtime_command(rt), "pull", image], timeout=3600)
    return result.returncode == 0


def _resolve_production_ref() -> str:
    """Return the effective colliderml-production git ref to clone."""
    return os.environ.get(COLLIDERML_PRODUCTION_REF_ENV) or COLLIDERML_PRODUCTION_REF


def production_checkout_dir(ref: str, cache_root: Optional[Path] = None) -> Path:
    """Cache directory of the pipeline checkout at ``ref``: ``<cache_root>/production/<sha256 of ref>``.

    Each ref has its own checkout, so runs at different refs never change
    each other's pipeline code. The name is the sha256 of the ref, so no two
    refs share a directory on any file system; ``git -C <dir> describe
    --tags`` shows which version a checkout holds.
    """
    root = (cache_root or default_cache_root()).expanduser().resolve()
    return root / "production" / hashlib.sha256(ref.encode()).hexdigest()


def _git(*args: str, timeout: int = 60) -> subprocess.CompletedProcess:
    """Run git; a timeout is a failed command (exit 124), like any other git failure."""
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(["git", *args], 124, stdout="", stderr=f"timed out after {timeout} s")


def _commit(clone_dir: Path, rev: str) -> Optional[str]:
    out = _git("-C", str(clone_dir), "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}")
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def _new_checkout(directory: Path, ref: str) -> None:
    """Fill the empty ``directory`` with the production repo at ``ref``, detached.

    ``git fetch`` takes a tag, a branch, a full ``refs/...`` name or a commit
    hash, so one shallow fetch serves them all. An abbreviated commit hash
    needs the history: then all branches and tags are fetched and the hash
    is resolved locally.
    """
    d = str(directory)
    for args in (("init", "--quiet", d), ("-C", d, "remote", "add", "origin", COLLIDERML_PRODUCTION_REPO)):
        out = _git(*args)
        if out.returncode != 0:
            raise ContainerRuntimeError(f"git {args[0]} failed in {directory}: {out.stderr.strip()}")
    fetched = _git("-C", d, "fetch", "--quiet", "--depth", "1", "origin", ref, timeout=600)
    if fetched.returncode == 0:
        want = _commit(directory, "FETCH_HEAD")
    else:
        everything = _git("-C", d, "fetch", "--quiet", "--tags", "origin",
                          "+refs/heads/*:refs/remotes/origin/*", timeout=600)
        if everything.returncode != 0:
            raise ContainerRuntimeError(
                f"Failed to fetch {COLLIDERML_PRODUCTION_REPO}: {everything.stderr.strip()}"
            )
        want = _commit(directory, ref) or _commit(directory, f"origin/{ref}")
    if want is None:
        raise ContainerRuntimeError(f"{COLLIDERML_PRODUCTION_REPO} has no ref '{ref}'")
    checkout = _git("-C", d, "checkout", "--quiet", "--detach", want)
    if checkout.returncode != 0:
        raise ContainerRuntimeError(f"Could not check out '{ref}' in {directory}: {checkout.stderr.strip()}")


def clone_colliderml_production(
    cache_root: Optional[Path] = None,
    *,
    ref: Optional[str] = None,
    force_refresh: bool = False,
) -> Path:
    """Clone or refresh the :mod:`colliderml-production` repository at ``ref`` into the cache.

    This is the mechanism that makes the public library a thin orchestrator:
    all pipeline scripts, stage YAML templates, and the container bootstrap
    script live in the production repo, and we fetch them on demand.

    Each ref has its own checkout (:func:`production_checkout_dir`), so
    concurrent runs at different refs (for example with
    ``COLLIDERML_PRODUCTION_REF``) do not switch each other's code. An
    existing checkout is fetched and moved to the ref's current commit only
    if it is not already there; when the fetch fails (for example without
    network), the checkout stays where it is. A new checkout is cloned into a temporary
    directory and renamed into place, so two runs starting together do not
    clone into the same directory.

    Args:
        cache_root: Cache directory (default: :func:`default_cache_root`).
        ref: Git ref to check out. Defaults to
            :data:`COLLIDERML_PRODUCTION_REF` (or the
            ``COLLIDERML_PRODUCTION_REF`` env var override).
        force_refresh: If ``True``, delete the checkout of this ref and
            clone it again. Use when the cache is suspected to be corrupt.

    Returns:
        Path to the checkout, ready to mount as ``/workspace``.
    """
    if shutil.which("git") is None:
        raise ContainerRuntimeError("git is not installed; it is needed to fetch the pipeline code.")
    target_ref = ref or _resolve_production_ref()
    clone_dir = production_checkout_dir(target_ref, cache_root)

    if force_refresh and clone_dir.exists():
        shutil.rmtree(clone_dir)

    if clone_dir.exists() and not (clone_dir / ".git").exists():
        # Not a git checkout: leave it alone rather than clone into it or delete it.
        raise ContainerRuntimeError(
            f"{clone_dir} exists but is not a git checkout. Move or delete it, "
            "and the next run clones the pipeline code there."
        )

    if not clone_dir.exists():
        clone_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=clone_dir.parent, prefix=".clone-"))
        try:
            print(f"Cloning {COLLIDERML_PRODUCTION_REPO} @ {target_ref} into {clone_dir} ...")
            _new_checkout(tmp, target_ref)
            try:
                os.rename(tmp, clone_dir)
            except OSError:
                if not (clone_dir / ".git").exists():
                    raise
                # another run cloned the same ref first: use that checkout
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
        return clone_dir

    # Existing checkout of this ref: move it only if the fetched ref points elsewhere.
    head = _commit(clone_dir, "HEAD")
    fetched = _git("-C", str(clone_dir), "fetch", "--quiet", "origin", target_ref, timeout=300)
    if fetched.returncode != 0 and head is not None:
        return clone_dir  # offline, or the fetch failed: keep the checkout as it is
    want = _commit(clone_dir, "FETCH_HEAD") if fetched.returncode == 0 else None
    if want is not None and want == head:
        return clone_dir
    if want is not None:
        checkout = _git("-C", str(clone_dir), "checkout", "--quiet", "--detach", want)
        if checkout.returncode == 0:
            return clone_dir
    raise ContainerRuntimeError(
        f"Could not check out '{target_ref}' in {clone_dir}.\n"
        "Check the network connection, or delete that directory to clone it again."
    )


def container_cache_dir() -> Path:
    """Return (creating it if needed) the cache directory mounted as ``/cache``.

    It is ``<default_cache_root()>/container_cache``, next to the production
    checkout and not inside it, so re-cloning the checkout keeps it. It holds
    what the in-container setup downloads on first use: the Geant4 datasets
    (about 2 GB). Everything else the stages need is in the images.
    """
    cache_dir = default_cache_root() / "container_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def run_stage(
    *,
    prod_root: Path,
    output_dir: Path,
    cache_dir: Path,
    script: str,
    config_path: str,
    stage: Optional[str] = None,
    image_kind: str = "sim",
    seed: int = 42,
    run_id: str = "0",
    image: Optional[str] = None,
    runtime: Optional[str] = None,
    timeout: Optional[float] = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run a single pipeline stage inside the container.

    Args:
        prod_root: Host path to the cloned production repo (mounted as
            ``/workspace`` inside the container).
        output_dir: Host directory for outputs (mounted as ``/output``).
        cache_dir: Host directory for external caches (mounted as
            ``/cache``).
        script: Stage script, relative to ``scripts/`` in the production
            repo (e.g. ``"simulation/pythia_gen.py"``).
        config_path: The stage's YAML config: a path relative to
            ``prod_root``, or an absolute path inside the container
            (``/output/...``).
        stage: Stage identifier written to ``pipeline_timing.csv``.
            Defaults to the script's file name.
        image_kind: ``"sim"`` or ``"reco"``: which environment the
            production repo's setup script prepares. Must match ``image``.
        seed: Random seed forwarded to the stage script.
        run_id: Run subdirectory under ``output_dir/runs/``.
        image: Container image reference. Defaults to the pinned image
            of ``image_kind``.
        runtime: Runtime to use; auto-detected if ``None``.
        timeout: Seconds after which the stage is abandoned. ``None``
            (the default) waits indefinitely: a pile-up 200 Geant4 stage
            can take hours.

    Returns:
        :class:`subprocess.CompletedProcess` for the container run.

    Raises:
        ContainerRuntimeError: If the production checkout predates the
            two-image pipeline (no stage environment script).
    """
    rt = runtime or get_container_runtime()
    if image is None:
        pinned = load_pipeline_config()
        image = pinned.reco_image if image_kind == "reco" else pinned.sim_image
    output_dir.mkdir(parents=True, exist_ok=True)

    if not (prod_root / STAGE_ENV_SCRIPT).is_file():
        raise ContainerRuntimeError(
            f"{prod_root} has no {STAGE_ENV_SCRIPT}: this colliderml-production "
            f"checkout is older than {COLLIDERML_PRODUCTION_REF}, which this version "
            "of colliderml needs. If it is the checkout in the colliderml cache, delete "
            "it and simulate() clones it again; if it is your own (prod_root=...), "
            "update it."
        )

    stage_label = stage or Path(script).stem
    # Overlay configs live in the output directory and come as container paths.
    container_config = config_path if config_path.startswith("/") else f"/workspace/{config_path}"

    # The stage's settings are positional parameters of a fixed command, so no
    # value is re-read as shell source.
    container_cmd = (
        'source "/workspace/$1" "$2" || exit 1; '
        'cd "/workspace/scripts/$(dirname "$4")" || exit 1; '
        'exec python3 "/workspace/$3" --record /output/pipeline_timing.csv --stage "$5" -- '
        'python3 "$(basename "$4")" --config "$6" --output /output/runs '
        '--output-subdir "$7" --seed "$8"'
    )

    settings = runtime_settings(rt)
    cmd: List[str] = [
        rt,
        *settings.global_args,
        "run",
        "--rm",
        *settings.run_args,
        "-v",
        f"{prod_root}:/workspace",
        "-v",
        f"{output_dir}:/output",
        "-v",
        f"{cache_dir}:/cache",
        "-e",
        "COLLIDERML_CACHE=/cache",
    ]
    # Proxy settings of the host, for the first-run download of the Geant4 data.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy"):
        if os.environ.get(name):
            cmd += ["-e", f"{name}={os.environ[name]}"]
    cmd += [
        "--entrypoint",
        "/bin/bash",
        image,
        "-c",
        container_cmd,
        "stage",
        STAGE_ENV_SCRIPT,
        image_kind,
        STAGE_TIMER_SCRIPT,
        script,
        stage_label,
        container_config,
        run_id,
        str(seed),
    ]
    return subprocess.run(cmd, timeout=timeout)


def run_pipeline(
    *,
    channel: str,
    output_dir: Path,
    stage_manifest: List[dict],
    seed: int = 42,
    run_id: str = "0",
    image: Optional[str] = None,
    reco_image: Optional[str] = None,
    prod_root: Optional[Path] = None,
    runtime: Optional[str] = None,
    on_stage_start: Optional[Callable[[int, int, str], None]] = None,
    on_stage_end: Optional[Callable[[int, int, str, int], None]] = None,
) -> List[StageRun]:
    """Run every stage in a manifest, stopping on the first non-zero exit.

    Args:
        channel: Physics channel (not used; kept for callers that pass it).
        output_dir: Host directory for outputs (mounted as ``/output``).
        stage_manifest: List of dicts produced by
            :func:`colliderml.simulate.pipeline.generate_stage_manifest`.
        seed: Random seed forwarded to each stage.
        run_id: Run subdirectory under ``output_dir/runs/``.
        image: Sim image reference. Defaults to the pinned image.
        reco_image: Reco image reference, used by the stages whose manifest
            entry has ``image == "reco"``. Defaults to the pinned image.
        prod_root: Host path to the production-repo clone. If ``None``,
            :func:`clone_colliderml_production` is called.
        runtime: Runtime to use; auto-detected if ``None``.
        on_stage_start: Optional callback ``(index, total, stage_name)``
            invoked before each stage.
        on_stage_end: Optional callback ``(index, total, stage_name,
            returncode)`` invoked after each stage.

    Returns:
        List of :class:`StageRun` results, one per executed stage.

    Raises:
        RuntimeError: If any stage exits non-zero.
    """
    rt = runtime or check_runtime_available()
    if prod_root is None:
        prod_root = clone_colliderml_production()
    cache_dir = container_cache_dir()

    output_dir.mkdir(parents=True, exist_ok=True)
    total = len(stage_manifest)
    results: List[StageRun] = []

    for i, stage in enumerate(stage_manifest):
        if on_stage_start is not None:
            on_stage_start(i, total, stage["name"])

        image_kind = stage.get("image", "sim")
        completed = run_stage(
            prod_root=prod_root,
            output_dir=output_dir,
            cache_dir=cache_dir,
            script=stage["script"],
            config_path=stage["config_path"],
            stage=stage["stage"],
            image_kind=image_kind,
            seed=seed,
            run_id=run_id,
            image=reco_image if image_kind == "reco" else image,
            runtime=rt,
        )
        stage_run = StageRun(
            name=stage["name"], stage=stage["stage"], returncode=completed.returncode
        )
        results.append(stage_run)

        if on_stage_end is not None:
            on_stage_end(i, total, stage["name"], completed.returncode)

        if completed.returncode != 0:
            raise RuntimeError(
                f"Stage '{stage['name']}' failed with exit code {completed.returncode}. "
                f"Check the container output above for details."
            )

    return results
