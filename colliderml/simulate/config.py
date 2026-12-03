"""Pinned pipeline versions for :func:`colliderml.simulate`.

The pipeline code (a git ref of the production repository) and the two container
images are pinned together in :file:`pipeline_config.yaml`, which ships as package
data. :func:`load_pipeline_config` reads it and applies the environment-variable
overrides, so a development branch or a locally built image can be tried without
editing the package.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from importlib import resources
from typing import Dict, Mapping, Optional

import yaml

_CONFIG_PACKAGE = "colliderml.simulate"
_CONFIG_FILENAME = "pipeline_config.yaml"

#: Environment variable that overrides each field of :class:`PipelineConfig`.
ENV_OVERRIDES = {
    "production_ref": "COLLIDERML_PRODUCTION_REF",
    "sim_image": "COLLIDERML_SIM_IMAGE",
    "reco_image": "COLLIDERML_RECO_IMAGE",
}


@dataclass(frozen=True)
class MadGraphProcess:
    """A MadGraph process compiled in advance, published for download.

    The MadGraph Init stage compiles the matrix elements and integration grids
    of a channel, which takes minutes for a process without extra jets and
    hours for the merged ttbar process. The compiled process only works in the
    image it was built in, so it is used only when the run uses the pinned sim
    image and the production checkout has the same init config
    (``init_config_sha256``) and the same build scripts (``build_inputs``).

    Attributes:
        url: Download location of the ``madgraph_process.tgz``.
        sha256: Checksum of that file.
        size: Size of that file in bytes; a download that grows past it stops.
        init_config: Init config it was built from, relative to the production
            checkout.
        init_config_sha256: Checksum of that config file.
        build_inputs: Other files of the production checkout that build the
            process (relative path to sha256).
    """

    url: str
    sha256: str
    size: int
    init_config: str
    init_config_sha256: str
    build_inputs: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineConfig:
    """Versions one :func:`~colliderml.simulate.simulate` call runs.

    Attributes:
        production_repo: Git URL of the repository with the pipeline scripts.
        production_ref: Tag, branch or commit of that repository.
        sim_image: Image for generation, Geant4, tracking and packaging.
        reco_image: Image for calorimeter digitisation and Pandora.
        madgraph_processes: Compiled MadGraph processes by channel, built in
            ``sim_image`` (see :class:`MadGraphProcess`).
        madgraph_configs: sha256 of the MadGraph stage configs of each known
            process, by channel, process name (``fxfx``, ``simple``) and stage.
    """

    production_repo: str
    production_ref: str
    sim_image: str
    reco_image: str
    madgraph_processes: Dict[str, MadGraphProcess] = field(default_factory=dict)
    madgraph_configs: Dict[str, Dict[str, Dict[str, str]]] = field(default_factory=dict)


def load_pipeline_config(environ: Optional[Mapping[str, str]] = None) -> PipelineConfig:
    """Read :file:`pipeline_config.yaml` and apply environment overrides.

    Args:
        environ: Environment to read overrides from. Defaults to ``os.environ``.

    Returns:
        The effective :class:`PipelineConfig`.

    Raises:
        ValueError: If the file lacks one of the four fields.
    """
    env = os.environ if environ is None else environ
    text = resources.files(_CONFIG_PACKAGE).joinpath(_CONFIG_FILENAME).read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{_CONFIG_FILENAME} did not parse to a mapping.")
    values = {}
    for name in ("production_repo", "production_ref", "sim_image", "reco_image"):
        value = env.get(ENV_OVERRIDES.get(name, ""), "") or data.get(name)
        if not value:
            raise ValueError(f"{_CONFIG_FILENAME} is missing required field '{name}'.")
        values[name] = str(value)
    processes: Dict[str, MadGraphProcess] = {}
    for channel, entry in (data.get("madgraph_processes") or {}).items():
        try:
            processes[str(channel)] = MadGraphProcess(
                url=str(entry["url"]),
                sha256=str(entry["sha256"]).lower(),
                size=int(entry["size"]),
                init_config=str(entry["init_config"]),
                init_config_sha256=str(entry["init_config_sha256"]).lower(),
                build_inputs={str(k): str(v).lower() for k, v in (entry.get("build_inputs") or {}).items()},
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"{_CONFIG_FILENAME}: madgraph_processes.{channel} needs url, sha256, size, "
                f"init_config and init_config_sha256 ({exc})."
            ) from exc
    known: Dict[str, Dict[str, Dict[str, str]]] = {}
    for channel, names in (data.get("madgraph_configs") or {}).items():
        known[str(channel)] = {
            str(name): {str(stage): str(sha).lower() for stage, sha in stages.items()}
            for name, stages in names.items()
        }
    return PipelineConfig(**values, madgraph_processes=processes, madgraph_configs=known)


__all__ = ["ENV_OVERRIDES", "MadGraphProcess", "PipelineConfig", "load_pipeline_config"]
