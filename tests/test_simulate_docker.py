"""Integration tests for :mod:`colliderml.simulate.docker`.

These tests hit the real container runtime and/or the real Git clone
endpoint, so they are marked ``integration`` and excluded from
``make test-fast``. Run with::

    pytest -m integration tests/test_simulate_docker.py

Or just the runtime smoke test (no network needed)::

    pytest tests/test_simulate_docker.py::test_get_container_runtime_detects_docker_or_podman
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from colliderml.simulate import docker as docker_mod
from colliderml.simulate.docker import (
    ContainerRuntimeError,
    clone_colliderml_production,
    default_cache_root,
    get_container_runtime,
)


@pytest.fixture(autouse=True)
def _no_host_probe(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Most tests fake subprocess.run for one command; keep the host probe out of their call lists."""
    if "real_probe" not in request.keywords:
        monkeypatch.setattr(docker_mod, "runtime_settings", lambda rt: docker_mod.RuntimeSettings())


def _podman_info(*, rootless=True, selinux=False, uid_sizes=(1,), driver="overlay", options=None) -> dict:
    return {
        "host": {
            "security": {"rootless": rootless, "selinuxEnabled": selinux},
            "idMappings": {"uidmap": [{"container_id": 0, "host_id": 1000 + i, "size": n}
                                      for i, n in enumerate(uid_sizes)]},
        },
        "store": {"graphDriverName": driver, "graphOptions": options or {}},
    }


def test_docker_gets_no_extra_options() -> None:
    settings = docker_mod.detect_runtime_settings(
        "docker", version_text="Docker version 27.3.1, build ce12230", tun_usable=False,
        selinux_enforcing=True, storage_dir="/tmp/x",
    )
    assert settings == docker_mod.RuntimeSettings()


def test_podman_installed_as_docker_is_detected() -> None:
    # lxplus: `docker` is the podman-docker emulation (RHEL 9, SELinux enforcing, no subuid, no tun)
    settings = docker_mod.detect_runtime_settings(
        "/usr/bin/docker",
        version_text="podman version 5.8.5",
        info=_podman_info(selinux=True, options={"overlay.mountopt": "nodev,metacopy=on"}),
        tun_usable=False,
    )
    assert settings.run_args == ("--security-opt", "label=disable", "--network", "host")
    assert settings.global_args == (
        "--storage-opt", "overlay.mountopt=nodev,metacopy=on",
        "--storage-opt", "overlay.ignore_chown_errors=true",
    )
    assert len(settings.notes) == 3


def test_podman_with_subuid_range_and_tun_is_left_alone() -> None:
    settings = docker_mod.detect_runtime_settings(
        "podman", version_text="podman version 5.2.2", info=_podman_info(uid_sizes=(1, 65536)),
        tun_usable=True,
    )
    assert settings == docker_mod.RuntimeSettings()


def test_ignore_chown_errors_already_configured_is_not_repeated() -> None:
    settings = docker_mod.detect_runtime_settings(
        "podman", info=_podman_info(options={"overlay.ignore_chown_errors": "true"}),
    )
    assert settings.global_args == ()


def test_vfs_store_gets_its_own_option_and_root_podman_none() -> None:
    vfs = docker_mod.detect_runtime_settings("podman", info=_podman_info(driver="vfs"))
    assert vfs.global_args == ("--storage-opt", "vfs.ignore_chown_errors=true")
    root = docker_mod.detect_runtime_settings(
        "podman", info=_podman_info(rootless=False, uid_sizes=(4294967295,)), tun_usable=False
    )
    assert root.global_args == () and root.run_args == ()


def test_storage_dir_sets_root_and_runroot_but_not_for_podman_hpc() -> None:
    settings = docker_mod.detect_runtime_settings(
        "podman", info=_podman_info(uid_sizes=(1, 65536), options={"overlay.mountopt": "nodev"}),
        storage_dir="/tmp/me/containers",
    )
    # --root drops the configured driver options, so they are passed along
    assert settings.global_args == (
        "--root", "/tmp/me/containers/storage", "--runroot", "/tmp/me/containers/run",
        "--storage-opt", "overlay.mountopt=nodev",
    )
    hpc = docker_mod.detect_runtime_settings(
        "podman-hpc", info=_podman_info(selinux=True), storage_dir="/tmp/me/containers", tun_usable=False
    )
    assert hpc.global_args == ()
    assert hpc.run_args == ("--security-opt", "label=disable", "--network", "host")


def test_structured_graph_options_become_valid_storage_options() -> None:
    # podman info reports mount_program as a mapping and image stores as a list
    options = {
        "overlay.mount_program": {"Executable": "/usr/bin/fuse-overlayfs", "Package": "fuse-overlayfs-1.13",
                                  "Version": "fuse-overlayfs: version 1.13"},
        "overlay.additionalImageStores": ["/opt/store-a", "/opt/store-b"],
        "overlay.imagestore": "/opt/store-b",
        "overlay.force_mask": "",
        "overlay.skip_mount_home": False,
    }
    settings = docker_mod.detect_runtime_settings("podman", info=_podman_info(driver="overlay", options=options))
    assert settings.global_args == (
        "--storage-opt", "overlay.mount_program=/usr/bin/fuse-overlayfs",
        "--storage-opt", "overlay.imagestore=/opt/store-a",
        "--storage-opt", "overlay.imagestore=/opt/store-b",
        "--storage-opt", "overlay.skip_mount_home=false",
        "--storage-opt", "overlay.ignore_chown_errors=true",
    )


@pytest.mark.real_probe
def test_a_failed_probe_is_not_cached_and_falls_back_to_the_relocated_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    calls = []
    answers = {"default": "", "relocated": json.dumps(_podman_info())}

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[-1] == "--version":
            return subprocess.CompletedProcess(cmd, 0, stdout="podman version 5.8.5", stderr="")
        out = answers["relocated"] if "--root" in cmd else answers["default"]
        return subprocess.CompletedProcess(cmd, 0 if out else 125, stdout=out, stderr="")

    monkeypatch.setattr(docker_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(docker_mod, "_SETTINGS_CACHE", {})
    monkeypatch.setattr(docker_mod, "_tun_usable", lambda: True)
    monkeypatch.setenv(docker_mod.CONTAINER_STORAGE_ENV, str(tmp_path / "s"))
    settings = docker_mod.runtime_settings("podman")
    assert "overlay.ignore_chown_errors=true" in settings.global_args
    monkeypatch.delenv(docker_mod.CONTAINER_STORAGE_ENV)
    answers["relocated"] = ""
    docker_mod.runtime_settings("podman")
    docker_mod.runtime_settings("podman")
    assert sum(c[-3:] == ["info", "--format", "json"] for c in calls) == 4  # not cached when it failed


def test_selinux_falls_back_to_the_host_when_info_is_missing() -> None:
    settings = docker_mod.detect_runtime_settings("podman", info={}, selinux_enforcing=True)
    assert "label=disable" in settings.run_args


@pytest.mark.real_probe
def test_runtime_settings_probes_once_and_applies_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    calls = []
    info = json.dumps(_podman_info(selinux=True))

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[-1] == "--version":
            return subprocess.CompletedProcess(cmd, 0, stdout="podman version 5.8.5\n", stderr="")
        if cmd[-3:] == ["info", "--format", "json"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=info, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(docker_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(docker_mod, "_tun_usable", lambda: False)
    monkeypatch.setattr(docker_mod, "_SETTINGS_CACHE", {})
    monkeypatch.setenv(docker_mod.CONTAINER_STORAGE_ENV, str(tmp_path / "store"))
    assert docker_mod.pull_image("img:1", runtime="docker", interactive=False) is True
    store = ["--root", str(tmp_path / "store" / "storage"), "--runroot", str(tmp_path / "store" / "run")]
    assert calls[0] == ["docker", "--version"]
    assert calls[1] == ["docker", "info", "--format", "json"]  # the configured store
    chown = ["--storage-opt", "overlay.ignore_chown_errors=true"]
    assert calls[2] == ["docker", *store, *chown, "image", "inspect", "img:1"]
    docker_mod.run_stage(prod_root=_prod_checkout(tmp_path), output_dir=tmp_path / "out",
                         cache_dir=tmp_path / "cache", script="a/b.py", config_path="c.yaml",
                         runtime="docker")
    assert len(calls) == 4  # probed once
    run = calls[-1]
    assert run[:len(store) + len(chown) + 3] == ["docker", *store, *chown, "run", "--rm"]
    assert run[run.index("--security-opt") + 1] == "label=disable"
    assert run[run.index("--network") + 1] == "host"


def test_get_container_runtime_detects_docker_or_podman() -> None:
    """Lightweight sanity check: detects whichever runtime is installed.

    Not marked integration because it only looks at ``$PATH`` — no daemon,
    no network. Skipped if neither runtime is installed (common on CI).
    """
    if not (shutil.which("docker") or shutil.which("podman")):
        pytest.skip("neither docker nor podman on PATH")
    rt = get_container_runtime()
    assert rt in docker_mod.SUPPORTED_RUNTIMES


def test_get_container_runtime_prefers_podman_hpc_over_podman(monkeypatch: pytest.MonkeyPatch) -> None:
    # where podman-hpc is installed, plain podman is on PATH as well
    monkeypatch.setattr(
        docker_mod.shutil, "which", lambda name: None if name == "docker" else f"/usr/bin/{name}"
    )
    assert get_container_runtime() == "podman-hpc"
    monkeypatch.setattr(
        docker_mod.shutil, "which", lambda name: "/usr/bin/podman" if name == "podman" else None
    )
    assert get_container_runtime() == "podman"


def test_image_defaults_follow_the_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(
        docker_mod.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0)
    )
    monkeypatch.setenv("COLLIDERML_SIM_IMAGE", "sim:env")
    monkeypatch.setenv("COLLIDERML_RECO_IMAGE", "reco:env")
    assert docker_mod.pull_image(runtime="podman", interactive=False) is True
    assert calls[-1] == ["podman", "image", "exists", "sim:env"]
    prod = _prod_checkout(tmp_path)
    for kind, expected in (("sim", "sim:env"), ("reco", "reco:env")):
        docker_mod.run_stage(prod_root=prod, output_dir=tmp_path / "out", cache_dir=tmp_path / "cache",
                             script="a/b.py", config_path="c.yaml", image_kind=kind, runtime="podman")
        assert expected in calls[-1]


def test_pull_image_pulls_what_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1 if cmd[1:3] == ["image", "inspect"] else 0)

    monkeypatch.setattr(docker_mod.subprocess, "run", fake_run)
    assert docker_mod.pull_image("img:1", runtime="docker", interactive=False) is True
    assert calls == [["docker", "image", "inspect", "img:1"], ["docker", "pull", "img:1"]]


def test_check_image_available_reads_the_podman_hpc_listing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Migrated images are listed by podman-hpc but not found by `image exists`."""
    listed = "ghcr.io/x/sw:pr-8 ghcr.io/x/sw@sha256:abc\nlocalhost/y/reco:1 localhost/y/reco@<none>\n"

    def fake_run(cmd, **kwargs):
        if cmd[1] == "images":
            return subprocess.CompletedProcess(cmd, 0, stdout=listed)
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(docker_mod.subprocess, "run", fake_run)
    for image in ("localhost/y/reco:1", "ghcr.io/x/sw:pr-8", "ghcr.io/x/sw@sha256:abc"):
        assert docker_mod.check_image_available(image, runtime="podman-hpc") is True
    assert docker_mod.check_image_available("localhost/y/reco:2", runtime="podman-hpc") is False


@pytest.mark.parametrize("runtime,query", [("docker", "inspect"), ("podman", "exists")])
def test_check_image_available_uses_the_runtime_query(
    monkeypatch: pytest.MonkeyPatch, runtime: str, query: str
) -> None:
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(docker_mod.subprocess, "run", fake_run)
    assert docker_mod.check_image_available("img:tag", runtime=runtime) is True
    assert calls == [[runtime, "image", query, "img:tag"]]


def _prod_checkout(tmp_path: Path) -> Path:
    prod = tmp_path / "prod"
    (prod / "scripts" / "cli").mkdir(parents=True)
    (prod / docker_mod.STAGE_ENV_SCRIPT).write_text("")
    return prod


def test_run_stage_builds_the_container_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(docker_mod.subprocess, "run", fake_run)
    prod = _prod_checkout(tmp_path)
    docker_mod.run_stage(
        prod_root=prod,
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        script="simulation/pandora_reco.py",
        config_path="configs/pandora.yaml",
        stage="pandora_reco",
        image_kind="reco",
        seed=7,
        run_id="3",
        image="reco:test",
        runtime="podman",
    )
    cmd, kwargs = calls[0]
    assert cmd[:3] == ["podman", "run", "--rm"]
    assert f"{prod}:/workspace" in cmd
    assert cmd[cmd.index("--entrypoint") + 1] == "/bin/bash"
    image_at = cmd.index("reco:test")
    assert cmd[image_at + 1] == "-c"
    # every setting is a positional parameter of the fixed in-container command
    assert cmd[image_at + 3:] == [
        "stage",
        "scripts/cli/docker_stage_env.sh",
        "reco",
        "scripts/cli/stage_timer.py",
        "simulation/pandora_reco.py",
        "pandora_reco",
        "/workspace/configs/pandora.yaml",
        "3",
        "7",
    ]
    inner = cmd[image_at + 2]
    assert 'source "/workspace/$1" "$2" || exit 1' in inner
    assert '--stage "$5" -- python3 "$(basename "$4")" --config "$6"' in inner
    assert "pandora_reco" not in inner and "configs/" not in inner
    assert kwargs["timeout"] is None


def test_run_stage_takes_container_config_paths_and_host_proxies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    monkeypatch.setattr(
        docker_mod.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0)
    )
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("https_proxy", "http://proxy:3128")
    docker_mod.run_stage(
        prod_root=_prod_checkout(tmp_path),
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        script="simulation/pythia_gen.py",
        config_path="/output/configs/0/pythia_generation__pythia_config.yaml",
        runtime="docker",
    )
    cmd = calls[0]
    assert "/output/configs/0/pythia_generation__pythia_config.yaml" in cmd
    assert "https_proxy=http://proxy:3128" in cmd
    assert not any(arg.startswith("HTTP_PROXY=") for arg in cmd)
    assert "pythia_gen" in cmd  # stage label defaults to the script name


def test_run_stage_rejects_a_checkout_without_the_stage_env_script(tmp_path: Path) -> None:
    (tmp_path / "prod").mkdir()
    with pytest.raises(ContainerRuntimeError, match="docker_stage_env.sh"):
        docker_mod.run_stage(
            prod_root=tmp_path / "prod",
            output_dir=tmp_path / "out",
            cache_dir=tmp_path / "cache",
            script="simulation/pythia_gen.py",
            config_path="c.yaml",
            runtime="docker",
        )


def test_run_pipeline_routes_stages_to_their_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    used = []

    def fake_run_stage(**kwargs):
        used.append((kwargs["stage"], kwargs["image_kind"], kwargs["image"]))
        return subprocess.CompletedProcess([], 0)

    monkeypatch.setattr(docker_mod, "run_stage", fake_run_stage)
    monkeypatch.setenv("COLLIDERML_CACHE", str(tmp_path / "cache"))
    manifest = [
        {"name": "Sim", "stage": "simulation", "script": "a.py", "config_path": "a.yaml", "image": "sim"},
        {"name": "Pandora", "stage": "pandora_reco", "script": "b.py", "config_path": "b.yaml", "image": "reco"},
        {"name": "Old entry", "stage": "digitization", "script": "c.py", "config_path": "c.yaml"},
    ]
    results = docker_mod.run_pipeline(
        channel="ttbar",
        output_dir=tmp_path / "out",
        stage_manifest=manifest,
        image="sim:test",
        reco_image="reco:test",
        prod_root=_prod_checkout(tmp_path),
        runtime="docker",
    )
    assert used == [
        ("simulation", "sim", "sim:test"),
        ("pandora_reco", "reco", "reco:test"),
        ("digitization", "sim", "sim:test"),
    ]
    assert [r.returncode for r in results] == [0, 0, 0]
    # the Geant4 cache sits next to the production checkout, not inside it
    assert (tmp_path / "cache" / "simulate" / "container_cache").is_dir()
    assert not (tmp_path / "prod" / ".cache").exists()


def _run_git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True,
                          env=env).stdout.strip()


def _origin(tmp_path: Path) -> Path:
    """A local repository with tags v1 and v2 and a branch main, as the production repo."""
    repo = tmp_path / "origin"
    repo.mkdir()
    _run_git(repo, "init", "-q", "-b", "main")
    for tag in ("v1", "v2"):
        (repo / "version.txt").write_text(tag)
        _run_git(repo, "add", "version.txt")
        _run_git(repo, "commit", "-q", "-m", tag)
        _run_git(repo, "tag", tag)
    return repo


@pytest.fixture
def origin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    repo = _origin(tmp_path)
    monkeypatch.setattr(docker_mod, "COLLIDERML_PRODUCTION_REPO", str(repo))
    return repo


def test_each_ref_has_its_own_checkout(tmp_path: Path, origin: Path) -> None:
    cache = tmp_path / "cache"
    v1 = clone_colliderml_production(cache_root=cache, ref="v1")
    v2 = clone_colliderml_production(cache_root=cache, ref="v2")
    assert v1 == cache.resolve() / "production" / hashlib.sha256(b"v1").hexdigest() and v1 != v2
    assert (v1 / "version.txt").read_text() == "v1" and (v2 / "version.txt").read_text() == "v2"
    # the same ref again: same directory, nothing moved
    assert clone_colliderml_production(cache_root=cache, ref="v1") == v1
    assert (v1 / "version.txt").read_text() == "v1"
    assert len(list((cache / "production").iterdir())) == 2


def test_a_branch_checkout_follows_the_branch(tmp_path: Path, origin: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "cache"
    main = clone_colliderml_production(cache_root=cache, ref="main")
    assert (main / "version.txt").read_text() == "v2"
    (origin / "version.txt").write_text("v3")
    _run_git(origin, "commit", "-q", "-am", "v3")
    assert clone_colliderml_production(cache_root=cache, ref="main") == main
    assert (main / "version.txt").read_text() == "v3"
    # a fetch that times out keeps the checkout
    real_run = docker_mod.subprocess.run

    def slow_fetch(cmd, **kw):
        if "fetch" in cmd:
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
        return real_run(cmd, **kw)

    monkeypatch.setattr(docker_mod.subprocess, "run", slow_fetch)
    assert clone_colliderml_production(cache_root=cache, ref="main") == main
    monkeypatch.setattr(docker_mod.subprocess, "run", real_run)
    # offline, the checkout stays at the last fetched commit
    subprocess.run(["git", "-C", str(main), "remote", "set-url", "origin", str(tmp_path / "gone")], check=True)
    assert clone_colliderml_production(cache_root=cache, ref="main") == main
    assert (main / "version.txt").read_text() == "v3"


def test_a_commit_ref_and_a_ref_with_a_slash(tmp_path: Path, origin: Path) -> None:
    cache = tmp_path / "cache"
    sha = _run_git(origin, "rev-parse", "v1")
    assert (clone_colliderml_production(cache_root=cache, ref=sha) / "version.txt").read_text() == "v1"
    _run_git(origin, "branch", "feature/x", "v1")
    checkout = clone_colliderml_production(cache_root=cache, ref="feature/x")
    assert checkout.parent == cache.resolve() / "production" and (checkout / "version.txt").read_text() == "v1"
    # refs that differ only in case or in characters a path cannot hold get their own directories
    _run_git(origin, "branch", "Feature/x", "v2")
    other = clone_colliderml_production(cache_root=cache, ref="Feature/x")
    assert other.name.lower() != checkout.name.lower() and (other / "version.txt").read_text() == "v2"
    assert (checkout / "version.txt").read_text() == "v1"
    full = clone_colliderml_production(cache_root=cache, ref="refs/heads/Feature/x")
    assert (full / "version.txt").read_text() == "v2"
    short = clone_colliderml_production(cache_root=cache, ref=sha[:10])
    assert (short / "version.txt").read_text() == "v1"
    long_ref = "b" * 250
    _run_git(origin, "branch", long_ref, "v2")
    assert (clone_colliderml_production(cache_root=cache, ref=long_ref) / "version.txt").read_text() == "v2"


def test_an_existing_checkout_works_offline(tmp_path: Path, origin: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "cache"
    v1 = clone_colliderml_production(cache_root=cache, ref="v1")
    subprocess.run(["git", "-C", str(v1), "remote", "set-url", "origin", str(tmp_path / "gone")], check=True)
    assert clone_colliderml_production(cache_root=cache, ref="v1") == v1


def test_an_unknown_ref_is_an_error_and_leaves_nothing(tmp_path: Path, origin: Path) -> None:
    cache = tmp_path / "cache"
    with pytest.raises(ContainerRuntimeError, match="has no ref 'nope'"):
        clone_colliderml_production(cache_root=cache, ref="nope")
    assert list((cache / "production").iterdir()) == []


def test_a_clone_that_loses_the_race_uses_the_other_checkout(
    tmp_path: Path, origin: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "cache"
    real_rename = os.rename

    def other_run_first(src, dst):
        shutil.copytree(src, dst)  # another run's clone lands first
        (Path(dst) / "marker").write_text("other run")
        raise OSError(39, "Directory not empty")

    monkeypatch.setattr(docker_mod.os, "rename", other_run_first)
    checkout = clone_colliderml_production(cache_root=cache, ref="v1")
    monkeypatch.setattr(docker_mod.os, "rename", real_rename)
    assert (checkout / "marker").read_text() == "other run"
    assert [p.name for p in (cache / "production").iterdir()] == [checkout.name]


def test_existing_directory_without_git_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep = docker_mod.production_checkout_dir("pipeline-v9", tmp_path) / "notes.txt"
    keep.parent.mkdir(parents=True)
    keep.write_text("mine")
    monkeypatch.setattr(docker_mod.subprocess, "run", lambda *a, **k: pytest.fail("git was called"))
    with pytest.raises(ContainerRuntimeError, match="is not a git checkout"):
        clone_colliderml_production(cache_root=tmp_path, ref="pipeline-v9")
    assert keep.read_text() == "mine"


def test_clone_needs_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker_mod.shutil, "which", lambda name: None)
    with pytest.raises(ContainerRuntimeError, match="git is not installed"):
        clone_colliderml_production(cache_root=tmp_path)


@pytest.mark.integration
def test_clone_colliderml_production_fetches_repo(tmp_path: Path) -> None:
    """Really clone the production repo at the pinned ref into a scratch dir.

    Marked integration because it needs GitHub network access (~30 s for a
    shallow clone). It also checks the stage list of this library against the
    scripts and configs of the pinned checkout.
    """
    from colliderml.simulate.pipeline import CHANNEL_STAGES, generate_stage_manifest

    clone = clone_colliderml_production(cache_root=tmp_path)
    assert clone.is_dir()
    assert (clone / ".git").exists()
    assert (clone / docker_mod.STAGE_ENV_SCRIPT).exists()
    assert (clone / docker_mod.STAGE_TIMER_SCRIPT).exists()
    for channel, stages in CHANNEL_STAGES.items():
        manifest = generate_stage_manifest(channel, prod_root=clone, particle_flow=True)
        assert [m["stage"] for m in manifest] == [s.stage for s in stages]
