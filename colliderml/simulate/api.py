"""Top-level :func:`simulate` orchestration function.

This is the user-facing entry point. It understands the four ways a caller
can drive a run:

1. By preset: ``simulate(preset="ttbar-quick")``
2. By explicit parameters: ``simulate(channel="higgs_portal", events=10, pileup=10)``
3. Locally (via Docker/Podman): the default
4. Remotely (via the backend SaaS): ``simulate(..., remote=True)``

All container lifecycle, production-repo cloning, and config generation is
delegated to :mod:`~colliderml.simulate.docker` and
:mod:`~colliderml.simulate.pipeline`. This module is deliberately thin — it
coordinates, prints progress, and wraps results in a user-friendly object.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

from colliderml.simulate.config import load_pipeline_config
from colliderml.simulate.docker import (
    RuntimeSettings,
    StageRun,
    check_runtime_available,
    clone_colliderml_production,
    default_cache_root,
    pull_image,
    run_pipeline,
    runtime_settings,
)
from colliderml.simulate.madgraph import (
    ENV_MADGRAPH_URL,
    SIMPLE,
    check_process_paths,
    choice_message,
    choose_process,
    count_hepmc_events,
    UnsafeOutputError,
    place_prebuilt,
    resolve_mode,
    simple_manifest,
)
from colliderml.simulate.pipeline import generate_stage_manifest, get_channel_stages
from colliderml.simulate.presets import Preset, resolve_preset


@dataclass
class SimulationResult:
    """The outcome of a successful :func:`simulate` call.

    Wraps enough metadata to inspect the run and find its output files.

    Attributes:
        channel: Physics channel that was simulated.
        events: Requested number of events.
        pileup: Pileup level.
        output_dir: Host directory passed as ``--output`` (one level above
            ``runs/<run_id>/``).
        run_dir: The per-run output directory containing the HepMC, EDM4hep,
            and parquet outputs (e.g. ``<output_dir>/runs/0/``).
        stages: Per-stage execution results.
        remote_request_id: Set only when ``remote=True`` — the backend's
            request identifier for later polling.
        particle_flow: Whether the run included particle flow and the final
            parquet tables.
        madgraph_process: MadGraph process of the run: ``"fxfx"`` (NLO ttbar
            with up to two extra jets, FxFx merged, as in the released
            samples), ``"simple"`` (NLO ttbar without extra jets),
            ``"custom"`` (the init config of a pipeline checkout that is not
            the pinned FxFx one, compiled in the run), or ``None`` for a
            channel without MadGraph.
        madgraph_prebuilt: ``True`` when the compiled FxFx process was
            downloaded instead of compiled in the run.
        madgraph_reason: Why the compiled FxFx process was not used.
    """

    channel: str
    events: int
    pileup: int
    output_dir: Path
    run_dir: Path
    stages: List[StageRun] = field(default_factory=list)
    remote_request_id: Optional[str] = None
    particle_flow: bool = False
    madgraph_process: Optional[str] = None
    madgraph_prebuilt: bool = False
    madgraph_reason: Optional[str] = None

    @property
    def metadata_path(self) -> Path:
        """``run_metadata.json`` of the run: versions, images and MadGraph process."""
        return self.output_dir / OVERLAY_SUBDIR / self.run_dir.name / METADATA_NAME

    @property
    def parquet_dir(self) -> Path:
        """Directory of the final tables of a particle-flow run.

        Laid out as ``<parquet_dir>/{truth,reco}/<table>/*.parquet``. Runs
        without particle flow do not create it; their per-run tables are
        under :attr:`run_dir`.
        """
        return self.output_dir / "parquet"

    def list_files(self) -> List[Path]:
        """List every file produced under :attr:`run_dir`, sorted."""
        if not self.run_dir.exists():
            return []
        return sorted(p for p in self.run_dir.rglob("*") if p.is_file())

    def tables(self) -> Dict[str, List[Path]]:
        """Final parquet files of a particle-flow run, by table name.

        Returns:
            Mapping such as ``{"pfos": [...], "tracks": [...]}``; empty for a
            run without particle flow.
        """
        found: Dict[str, List[Path]] = {}
        if not self.particle_flow:
            return found
        for path in sorted(self.parquet_dir.glob("*/*/*.parquet")):
            found.setdefault(path.parent.name, []).append(path)
        return found

    def __repr__(self) -> str:  # pragma: no cover - trivial
        n_files = len(self.list_files())
        return (
            f"SimulationResult(channel={self.channel!r}, events={self.events}, "
            f"pileup={self.pileup}, files={n_files}, run_dir={str(self.run_dir)!r})"
        )


#: Where the per-run stage configs are written, inside the output directory.
OVERLAY_SUBDIR = "configs"

#: Provenance of a run, next to its stage configs (and in ``parquet/`` of a
#: particle-flow run).
METADATA_NAME = "run_metadata.json"

_RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")

#: Upper limit of the default thread count (:func:`default_threads`).
MAX_DEFAULT_THREADS = 8


def default_threads(events: int) -> int:
    """Thread count for Geant4 and ACTS when the caller gives none.

    The CPUs this process may use, at most :data:`MAX_DEFAULT_THREADS` (a
    shared login node such as lxplus has 16) and at most one per event (both
    stages run events in parallel), and at least 2 (with one thread the
    ddsim of the pinned sim image writes every event twice).
    """
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 2
    return max(2, min(cpus, MAX_DEFAULT_THREADS, events))


def _apply_runtime_overrides(
    manifest: list,
    *,
    prod_root: Path,
    output_dir: Path,
    run_id: str,
    events: int,
    pileup: int,
    seed: int,
    threads: Optional[int] = None,
    pandora_processes: Optional[int] = None,
) -> list:
    """Write per-run stage configs so the caller's kwargs actually take effect.

    Each stage in the manifest points at a static YAML config under
    ``prod_root/configs_development/docker_test/<channel>/`` with hardcoded
    defaults (e.g. ``events: 10``). This helper:

      1. Reads each stage's original YAML.
      2. Overrides the keys below with the caller's values, only where the
         key already exists in the YAML (we do not add fields a stage script
         does not know about) and the value is not ``None``.
      3. Writes the result to
         ``<output_dir>/configs/<run_id>/<stage>__<original_basename>``.
      4. Returns a manifest whose ``config_path`` entries are the container
         paths of those files (``/output/configs/...``).

    Keys: ``events`` (left alone where the config says ``-1``, "all events of
    the input file"; a config with ``events_factor`` gets
    ``events * events_factor + events_margin``, whole numbers, for a
    generator whose merging step drops part of the events), ``pileup``, ``seed``, ``threads``, ``processes`` (the
    Pandora stage's process count), ``run_size`` and ``chunk_size`` (packaging;
    both set to ``events``, because the one run holds all events and they go
    into one file per table) and ``hard_scatter_file`` (where the MadGraph
    stage left its output for this ``run_id``).

    The configs sit in the output directory, so two runs with different
    output directories never share a file, and the configs a run used stay
    next to its results.
    """
    import yaml

    overlay_root = output_dir / OVERLAY_SUBDIR / run_id
    # Not exist_ok: creating the directory reserves the run, so a second call that
    # passed the check in simulate() at the same moment stops here.
    overlay_root.mkdir(parents=True)

    # madgraph_gen.py stages its unsplit output under runs/all/<run>/ for a
    # numeric run id and in the run directory itself otherwise.
    hard_scatter_dir = f"all/{run_id}" if run_id.isdigit() else run_id
    overrides = {
        "events": events,
        "pileup": pileup,
        "seed": seed,
        "threads": threads,
        "processes": pandora_processes,
        "run_size": events,
        "chunk_size": events,
        "hard_scatter_file": f"/output/runs/{hard_scatter_dir}/events.hepmc.gz",
    }

    new_manifest = []
    for stage in manifest:
        with open(prod_root / stage["config_path"]) as f:
            cfg = yaml.safe_load(f) or {}

        for key, value in overrides.items():
            if key not in cfg or value is None:
                continue
            if key == "events" and cfg[key] == -1:
                # -1 means "every event of the stage's input file"; the stages after
                # digitisation rely on it (reco_tables refuses an event cap).
                continue
            if key == "events" and ("events_factor" in cfg or "events_margin" in cfg):
                # FxFx merging keeps about half of the MadGraph events.
                value = value * _whole_number(cfg, "events_factor", 1) + _whole_number(cfg, "events_margin", 0)
            cfg[key] = value

        name = f"{stage['stage']}__{Path(stage['config_path']).name}"
        with open(overlay_root / name, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        new_stage = dict(stage)
        new_stage["config_path"] = f"/output/{OVERLAY_SUBDIR}/{run_id}/{name}"
        new_manifest.append(new_stage)

    return new_manifest


def _whole_number(cfg: Dict[str, object], key: str, default: int) -> int:
    """``cfg[key]`` (``default`` if absent) as a non-negative whole number, as run_pipeline_docker.sh reads it."""
    value = cfg.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{key} must be a non-negative whole number, got {value!r}")
    return value


def _check_hard_scatter_events(path: Path, needed: int) -> None:
    """Fail right after MadGraph if it showered fewer events than the run needs."""
    found = count_hepmc_events(path) if path.is_file() else 0
    if found < needed:
        raise RuntimeError(
            f"MadGraph Generation wrote {found} showered events to {path}, fewer than the "
            f"{needed} of the run (FxFx merging keeps about half of the generated events). "
            "Run again with another seed or output directory."
        )


def _library_version() -> str:
    from colliderml import __version__

    return __version__


def _git_commit(checkout: Path) -> Optional[str]:
    """Commit of a git checkout, with ``-dirty`` for local changes; ``None`` if git cannot tell."""
    import subprocess

    def git(*args: str) -> Optional[str]:
        try:
            out = subprocess.run(["git", "-C", str(checkout), *args], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    if not commit:
        return None
    status = git("status", "--porcelain")
    if status is None:
        return f"{commit} (status unknown)"
    return f"{commit}-dirty" if status else commit


def _default_output_dir(channel: str, pileup: int, events: int) -> Path:
    """Compute a sensible default output directory if the caller didn't give one."""
    return (Path.cwd() / "colliderml_output" / f"{channel}_pu{pileup}_{events}evt").resolve()


def _coerce_preset(
    preset: Optional[Union[str, Preset]],
    *,
    channel: Optional[str],
    events: Optional[int],
    pileup: Optional[int],
    particle_flow: Optional[bool] = None,
) -> tuple[str, int, int, bool]:
    """Merge a preset (if given) with explicit arguments.

    Explicit arguments win over preset values — this lets users take a
    preset as a starting point and bump, say, the pileup without writing
    their own preset.

    Returns:
        ``(channel, events, pileup, particle_flow)``.
    """
    if preset is not None:
        resolved = resolve_preset(preset) if isinstance(preset, str) else preset
        final_channel = channel or resolved.channel
        final_events = events if events is not None else resolved.events
        final_pileup = pileup if pileup is not None else resolved.pileup
        final_particle_flow = resolved.particle_flow if particle_flow is None else particle_flow
    else:
        if channel is None:
            raise ValueError(
                "simulate() requires either a preset or an explicit `channel`. "
                "Try colliderml.simulate(preset='ttbar-quick')."
            )
        if events is None:
            raise ValueError(
                "simulate() requires `events` when no preset is given. "
                "For example: colliderml.simulate(channel='ttbar', events=10)."
            )
        final_channel = channel
        final_events = int(events)
        final_pileup = int(pileup) if pileup is not None else 0
        final_particle_flow = bool(particle_flow)

    # Channel sanity: catches typos at call time instead of container runtime.
    get_channel_stages(final_channel)
    if int(final_events) < 1:
        raise ValueError(f"`events` must be at least 1, got {final_events}.")
    if int(final_pileup) < 0:
        raise ValueError(f"`pileup` must not be negative, got {final_pileup}.")
    return final_channel, int(final_events), int(final_pileup), bool(final_particle_flow)


def _simulate_remote(
    *, channel: str, events: int, pileup: int, seed: int
) -> SimulationResult:
    """Delegate to the remote SaaS client (see :mod:`colliderml.remote`).

    The heavy-weight import is deferred so users who only do local sim do
    not pay for ``requests`` at import time.
    """
    try:
        from colliderml.remote import submit  # noqa: WPS433 (deferred import by design)
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "remote=True requires the remote extra: pip install 'colliderml[remote]'"
        ) from exc

    submission = submit(channel=channel, events=events, pileup=pileup, seed=seed)
    return SimulationResult(
        channel=channel,
        events=events,
        pileup=pileup,
        output_dir=Path.cwd() / "colliderml_output",
        run_dir=Path.cwd() / "colliderml_output" / "remote" / str(submission.request_id),
        stages=[],
        remote_request_id=str(submission.request_id),
    )


def simulate(
    *,
    preset: Optional[Union[str, Preset]] = None,
    channel: Optional[str] = None,
    events: Optional[int] = None,
    pileup: Optional[int] = None,
    seed: int = 42,
    output_dir: Optional[Union[str, Path]] = None,
    image: Optional[str] = None,
    reco_image: Optional[str] = None,
    particle_flow: Optional[bool] = None,
    threads: Optional[int] = None,
    pandora_processes: Optional[int] = None,
    prebuilt_madgraph: bool = True,
    madgraph_process: Optional[str] = None,
    remote: bool = False,
    run_id: str = "0",
    prod_root: Optional[Union[str, Path]] = None,
    runtime: Optional[str] = None,
    quiet: bool = False,
) -> SimulationResult:
    """Run the ColliderML simulation pipeline.

    The pipeline is: event generation (Pythia, or MadGraph + Pythia for
    NLO channels) → detector simulation (Geant4 via DDSim) → tracker
    digitization, ACTS tracking and vertexing. With ``particle_flow=True``
    it continues with calorimeter digitization and Pandora particle flow,
    and writes the final parquet tables (particles, generator_particles,
    tracker_simhits, tracker_hits, tracks, truth_tracks, vertices,
    calo_cells, calo_clusters, pfos) to ``<output_dir>/parquet/``. Every
    stage runs inside a container.

    Args:
        preset: Named preset (e.g. ``"ttbar-pflow-quick"``). Sets
            ``channel``, ``events``, ``pileup`` and ``particle_flow`` if
            they are not given explicitly. See
            :func:`~colliderml.simulate.load_presets`.
        channel: Physics channel (e.g. ``"ttbar"``, ``"higgs_portal"``).
        events: Number of events to simulate.
        pileup: Pileup level (``0`` for no pileup, ``200`` for HL-LHC).
        seed: Random seed forwarded to each stage.
        output_dir: Host directory for outputs. Defaults to
            ``./colliderml_output/<channel>_pu<pileup>_<events>evt/``.
        image: Sim image reference (generation, Geant4, tracking,
            packaging). Defaults to the pinned image, see
            :func:`~colliderml.simulate.load_pipeline_config`.
        reco_image: Reco image reference (calorimeter digitization and
            Pandora). Defaults to the pinned image. Only used with
            ``particle_flow=True``.
        particle_flow: Run the stages after tracking. Defaults to the
            preset's setting, or ``False`` without a preset.
        threads: Threads for Geant4 and ACTS, 2 or more. Defaults to
            :func:`default_threads`: the available CPUs, at most 8 and at
            most one per event.
        pandora_processes: Concurrent Pandora processes. Defaults to the
            stage config's value (1). One process needs about 2 GB without
            pileup and about 6 GB at pileup 200.
        prebuilt_madgraph: Download the MadGraph process compiled in the
            pinned sim image instead of running the MadGraph Init stage, where
            :file:`pipeline_config.yaml` lists one for the channel. ``False``
            skips the download and compiles the FxFx process in the run
            (hours), unless ``madgraph_process="simple"``.
        madgraph_process: What runs when the compiled FxFx ttbar process
            cannot be used (download failure, size or sha256 mismatch,
            another sim image, changed init config or build scripts).
            ``"auto"``: the simple process, NLO ttbar without extra jets,
            compiled in the run in about 5 minutes, with a warning.
            ``"compile"``: the FxFx process, compiled in the run (hours).
            ``"simple"``: always the simple process, without the download.
            Defaults to ``$COLLIDERML_MADGRAPH_PROCESS``, else ``"auto"``.
            Local runs only.
        remote: If ``True``, submit the job to the SaaS backend instead of
            running locally. Requires ``pip install 'colliderml[remote]'``.
            The backend does not run particle flow yet.
        run_id: Subdirectory under ``output_dir/runs/`` for this run.
            Particle-flow runs must keep the default ``"0"``.
        prod_root: Host path to an existing :mod:`colliderml-production`
            checkout. Leave ``None`` to auto-clone on first use.
        runtime: Override container runtime (``"docker"``, ``"podman"`` or
            ``"podman-hpc"``). Auto-detected if ``None``.
        quiet: Suppress per-stage progress messages.

    Returns:
        :class:`SimulationResult` with paths to the outputs and per-stage
        results.

    Raises:
        ValueError: If neither a preset nor explicit channel/events are
            supplied, if the requested channel is unknown, if a count is
            out of range, if ``madgraph_process`` is not one of ``"auto"``,
            ``"compile"`` and ``"simple"``, or if ``remote=True`` is combined
            with particle flow.
        FileExistsError: If the output directory already holds this run.
        ContainerRuntimeError: If ``remote=False`` and no container runtime
            is available locally.
        RuntimeError: If any pipeline stage exits non-zero.
    """
    resolved_channel, resolved_events, resolved_pileup, use_particle_flow = _coerce_preset(
        preset, channel=channel, events=events, pileup=pileup, particle_flow=particle_flow
    )

    if not _RUN_ID_PATTERN.fullmatch(run_id) or run_id == "all":
        # "all" is the directory in which the MadGraph stage keeps its unsplit output
        raise ValueError(
            f"`run_id` must be a plain name (letters, digits, '_', '.', '-') other than "
            f"'all', got {run_id!r}."
        )
    if use_particle_flow and run_id != "0":
        raise ValueError(
            "Particle-flow runs write one run per output directory: keep run_id='0' "
            "and give each run its own output_dir."
        )
    if threads is not None and threads < 2:
        # With one thread the ddsim of the pinned sim image writes every event twice.
        raise ValueError(f"`threads` must be at least 2, got {threads}.")
    if pandora_processes is not None and pandora_processes < 1:
        raise ValueError(f"`pandora_processes` must be at least 1, got {pandora_processes}.")

    if remote:
        if madgraph_process is not None:
            raise ValueError(
                "madgraph_process applies to local runs only; the backend chooses its own process."
            )
        if use_particle_flow:
            raise ValueError(
                "Particle flow is not available with remote=True yet. Run it locally, "
                "or pass particle_flow=False to stop after tracking."
            )
        return _simulate_remote(
            channel=resolved_channel,
            events=resolved_events,
            pileup=resolved_pileup,
            seed=seed,
        )

    # Local container path.
    mg_mode = resolve_mode(madgraph_process)
    out_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else _default_output_dir(resolved_channel, resolved_pileup, resolved_events)
    )
    # Stages pick up files by name, so leftovers of an earlier run would be mixed in.
    # A particle-flow run packages every run directory it finds, so it needs the output
    # directory to itself.
    if use_particle_flow:
        leftovers = [out_dir / "runs", out_dir / OVERLAY_SUBDIR, out_dir / "parquet"]
    else:
        leftovers = [out_dir / "runs" / run_id, out_dir / OVERLAY_SUBDIR / run_id]
    existing = [str(p) for p in leftovers if p.exists()]
    if existing:
        raise FileExistsError(
            f"{out_dir} already holds a run ({', '.join(existing)}). "
            "Choose a new output_dir" + ("." if use_particle_flow else " or another run_id.")
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    pinned = load_pipeline_config()
    resolved_sim_image = image or pinned.sim_image
    resolved_reco_image = reco_image or pinned.reco_image

    rt = check_runtime_available(runtime)
    if not quiet:
        for note in runtime_settings(rt).notes:
            print(f"{rt}: {note}")
    if str(default_cache_root()).startswith("/afs/") and not os.environ.get("COLLIDERML_CACHE"):
        # CERN lxplus: home directories are on AFS, with a small quota.
        print(
            f"warning: the cache {default_cache_root()} is on AFS. It needs about 3 GB; "
            "set COLLIDERML_CACHE to a local directory, for example /tmp/$USER/colliderml.",
            file=sys.stderr,
        )
    needed_images = [resolved_sim_image]
    if use_particle_flow:
        needed_images.append(resolved_reco_image)
    for needed in needed_images:
        if not pull_image(needed, runtime=rt):
            raise RuntimeError(f"Container image {needed} not available. Cannot proceed.")

    prod = (
        Path(prod_root).expanduser().resolve()
        if prod_root is not None
        else clone_colliderml_production()
    )

    manifest = generate_stage_manifest(
        resolved_channel, prod_root=prod, particle_flow=use_particle_flow
    )
    # Before the per-run configs, which are written from the chosen process's configs.
    choice = choose_process(
        manifest,
        mode=mg_mode,
        try_prebuilt=prebuilt_madgraph,
        channel=resolved_channel,
        processes=pinned.madgraph_processes,
        prod_root=prod,
        output_dir=out_dir,
        cache_dir=default_cache_root() / "madgraph",
        sim_image=resolved_sim_image,
        pinned_sim_image=load_pipeline_config(environ={}).sim_image,
        url=os.environ.get(ENV_MADGRAPH_URL) or None,
        quiet=quiet,
    )
    if choice is not None:
        if choice.process == SIMPLE:
            manifest = simple_manifest(manifest, prod)
        check_process_paths(manifest, prod, out_dir)
        message = choice_message(choice)
        if message:
            print(message, file=sys.stderr, flush=True)
    if threads is None:
        threads = default_threads(resolved_events)
    # Apply the caller's kwargs by writing per-run stage configs under
    # <output_dir>/configs/<run_id>/. Each stage script reads its config
    # from disk, so without them the static configs would win.
    manifest = _apply_runtime_overrides(
        manifest,
        prod_root=prod,
        output_dir=out_dir,
        run_id=run_id,
        events=resolved_events,
        pileup=resolved_pileup,
        seed=seed,
        threads=threads,
        pandora_processes=pandora_processes,
    )
    # After the per-run configs: writing them reserves the run in out_dir.
    if choice is not None and choice.prebuilt:
        try:
            manifest = place_prebuilt(manifest, choice, out_dir)
        except UnsafeOutputError:
            raise
        except OSError as exc:
            raise RuntimeError(
                f"Could not put the compiled MadGraph process into {choice.destination} ({exc}). "
                "Choose a new output_dir."
            ) from exc
    metadata = {
        "colliderml_version": _library_version(),
        "channel": resolved_channel,
        "events": resolved_events,
        "pileup": resolved_pileup,
        "seed": seed,
        "particle_flow": use_particle_flow,
        "production_ref": pinned.production_ref if prod_root is None else None,
        "production_checkout": str(prod),
        "production_commit": _git_commit(prod),
        "sim_image": resolved_sim_image,
        "reco_image": resolved_reco_image if use_particle_flow else None,
        "madgraph": choice.metadata() if choice is not None else None,
    }
    metadata_text = json.dumps(metadata, indent=2) + "\n"
    metadata_file = out_dir / OVERLAY_SUBDIR / run_id / METADATA_NAME
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    metadata_file.write_text(metadata_text, encoding="utf-8")
    stage_ids = [stage["stage"] for stage in manifest]
    hard_scatter_dir = f"all/{run_id}" if run_id.isdigit() else run_id

    def _on_start(i: int, total: int, name: str) -> None:
        if not quiet:
            print(f"  [{i + 1}/{total}] {name} ...", flush=True)

    def _on_end(i: int, total: int, name: str, rc: int) -> None:
        if not quiet:
            status = "done" if rc == 0 else f"FAILED (exit {rc})"
            print(f"  [{i + 1}/{total}] {name}: {status}", flush=True)
        if rc == 0 and stage_ids[i] == "madgraph_generation":
            _check_hard_scatter_events(
                out_dir / "runs" / hard_scatter_dir / "events.hepmc.gz", resolved_events
            )

    if not quiet:
        print(
            f"Running {resolved_channel} pipeline "
            f"({resolved_events} events, pileup={resolved_pileup}"
            f"{', particle flow' if use_particle_flow else ''}) ..."
        )

    stage_results = run_pipeline(
        channel=resolved_channel,
        output_dir=out_dir,
        stage_manifest=manifest,
        seed=seed,
        run_id=run_id,
        image=resolved_sim_image,
        reco_image=resolved_reco_image,
        prod_root=prod,
        runtime=rt,
        on_stage_start=_on_start,
        on_stage_end=_on_end,
    )

    run_dir = out_dir / "runs" / run_id
    result = SimulationResult(
        channel=resolved_channel,
        events=resolved_events,
        pileup=resolved_pileup,
        output_dir=out_dir,
        run_dir=run_dir,
        stages=list(stage_results),
        particle_flow=use_particle_flow,
        madgraph_process=choice.process if choice is not None else None,
        madgraph_prebuilt=bool(choice is not None and choice.prebuilt),
        madgraph_reason=choice.reason if choice is not None else None,
    )
    if use_particle_flow and result.parquet_dir.is_dir():
        # the tables carry the provenance of the run that wrote them
        try:
            (result.parquet_dir / METADATA_NAME).write_text(metadata_text, encoding="utf-8")
        except OSError as exc:
            # e.g. parquet/ written as root by Docker
            print(
                f"warning: could not write {result.parquet_dir / METADATA_NAME} ({exc}); "
                f"the run metadata is in {metadata_file}",
                file=sys.stderr,
            )
    if not quiet:
        print(f"Done. Output: {run_dir}")
        if choice is not None:
            how = "downloaded" if choice.prebuilt else "compiled in the run"
            print(f"MadGraph process: {choice.process} ({how}); see {result.metadata_path}")
        if run_dir.exists():
            for fp in sorted(run_dir.glob("*")):
                if fp.is_file():
                    size_mb = fp.stat().st_size / (1024 * 1024)
                    print(f"  {fp.name} ({size_mb:.1f} MB)")
        if use_particle_flow:
            print(f"Tables: {result.parquet_dir}")
            for name in result.tables():
                print(f"  {name}")

    return result


__all__ = ["simulate", "SimulationResult"]
