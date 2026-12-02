"""Unit tests for :mod:`colliderml.simulate.madgraph` (compiled MadGraph processes)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List

import pytest
import yaml

from colliderml.simulate import madgraph as mg_mod
from colliderml.simulate.config import MadGraphProcess, load_pipeline_config

INIT = "configs_development/docker_test/ttbar/madgraph_init_config.yaml"
GEN = "configs_development/docker_test/ttbar/madgraph_generation_config.yaml"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _setup(tmp_path: Path, payload: bytes = b"compiled process") -> tuple:
    prod = tmp_path / "prod"
    init = prod / INIT
    init.parent.mkdir(parents=True)
    where = {"campaign": "docker_test", "dataset": "ttbar", "version": "v1", "common": {"output_base_dir": "/output"}}
    init.write_text(yaml.safe_dump(dict(where, mg_generate_command="generate p p > t t~ [QCD]\nadd process p p > t t~ j [QCD]\n")))
    (prod / GEN).write_text(yaml.safe_dump(dict(where, events=50)))
    source = tmp_path / "published.tgz"
    source.write_bytes(payload)
    builder = prod / "scripts" / "simulation" / "madgraph_init.py"
    builder.parent.mkdir(parents=True)
    builder.write_text("# builder\n")
    process = MadGraphProcess(url=source.as_uri(), sha256=_sha(payload), size=len(payload), init_config=INIT,
                              init_config_sha256=_sha(init.read_bytes()),
                              build_inputs={"scripts/simulation/madgraph_init.py": _sha(builder.read_bytes())})
    manifest: List[Dict[str, str]] = [
        {"stage": "madgraph_init", "config_path": INIT},
        {"stage": "madgraph_generation", "config_path": GEN},
    ]
    return prod, process, manifest


def _choose(tmp_path: Path, prod: Path, process: MadGraphProcess, manifest, **kw):
    args = dict(mode="auto", try_prebuilt=True, channel="ttbar", processes={"ttbar": process}, prod_root=prod,
                output_dir=tmp_path / "out", cache_dir=tmp_path / "cache", sim_image="sim@1",
                pinned_sim_image="sim@1", quiet=True)
    args.update(kw)
    return mg_mod.choose_process(manifest, **args)


def _use(tmp_path: Path, prod: Path, process: MadGraphProcess, manifest, **kw):
    """Choose, and place the process if it is the prebuilt one: (manifest, choice)."""
    choice = _choose(tmp_path, prod, process, manifest, **kw)
    if choice.prebuilt:
        return mg_mod.place_prebuilt(manifest, choice, kw.get("output_dir", tmp_path / "out")), choice
    return manifest, choice


def test_compiled_process_replaces_the_init_stage(tmp_path: Path) -> None:
    prod, process, manifest = _setup(tmp_path)
    new, choice = _use(tmp_path, prod, process, manifest)
    assert (choice.process, choice.prebuilt, choice.reason) == ("fxfx", True, None)
    assert mg_mod.choice_message(choice) is None
    assert [m["stage"] for m in new] == ["madgraph_generation"]
    placed = tmp_path / "out" / "docker_test" / "ttbar" / "v1" / "madgraph_process.tgz"
    assert placed.read_bytes() == b"compiled process"
    assert (tmp_path / "cache" / f"{process.sha256}.tgz").is_file()
    # second run: from the cache, even with the source gone
    (tmp_path / "published.tgz").unlink()
    new, choice = _use(tmp_path, prod, process, manifest, output_dir=tmp_path / "out2")
    assert choice.prebuilt and len(new) == 1


def test_nothing_is_written_to_the_output_directory_before_placing(tmp_path: Path) -> None:
    prod, process, manifest = _setup(tmp_path)
    choice = _choose(tmp_path, prod, process, manifest)
    assert choice.prebuilt and not (tmp_path / "out").exists()


@pytest.mark.parametrize("change", ["image", "config", "builder", "channel"])
def test_a_mismatch_falls_back_to_the_simple_process(tmp_path: Path, change: str) -> None:
    prod, process, manifest = _setup(tmp_path)
    kw = {}
    if change == "image":
        kw["sim_image"] = "sim@2"
    elif change == "config":
        (prod / INIT).write_text((prod / INIT).read_text() + "mg_generate_command: other\n")
    elif change == "builder":
        (prod / "scripts/simulation/madgraph_init.py").write_text("# changed builder\n")
    else:
        kw["processes"] = {}
    choice = _choose(tmp_path, prod, process, manifest, **kw)
    assert choice.process == "simple" and not choice.prebuilt and choice.reason
    assert not (tmp_path / "cache").exists()
    message = mg_mod.choice_message(choice)
    assert message.startswith("warning:") and choice.reason in message
    assert "46" in message and "53" in message and "62" in message and "compile" in message
    # with the opt-in, the FxFx process is compiled instead
    choice = _choose(tmp_path, prod, process, manifest, mode="compile", **kw)
    # a changed (or unpinned) init config is not recorded as the FxFx process
    expected = "custom" if change in ("config", "channel") else "fxfx"
    assert (choice.process, choice.prebuilt) == (expected, False) and choice.reason
    assert "hours" in mg_mod.choice_message(choice)


def test_generation_reading_another_process_directory_is_a_mismatch(tmp_path: Path) -> None:
    prod, process, manifest = _setup(tmp_path)
    gen = yaml.safe_load((prod / GEN).read_text())
    (prod / GEN).write_text(yaml.safe_dump(dict(gen, version="v1_simple")))
    choice = _choose(tmp_path, prod, process, manifest)
    assert choice.process == "simple" and "another directory" in choice.reason
    assert not (tmp_path / "cache").exists()


def test_urls_in_messages_carry_no_credentials(tmp_path: Path) -> None:
    prod, process, manifest = _setup(tmp_path)
    secret = "http://user:pw@127.0.0.1:9/p.tgz?token=abc#frag"
    choice = _choose(tmp_path, prod, process, manifest, url=secret)
    assert "http://127.0.0.1:9/p.tgz" in choice.reason
    for word in ("user", "pw", "token", "abc", "frag"):
        assert word not in choice.reason
    assert mg_mod.display_url("https://host/a.tgz") == "https://host/a.tgz"


def test_the_0_5_1_interface_still_works(tmp_path: Path) -> None:
    prod, process, manifest = _setup(tmp_path)
    args = dict(channel="ttbar", processes={"ttbar": process}, prod_root=prod, output_dir=tmp_path / "out",
                cache_dir=tmp_path / "cache", sim_image="sim@1", pinned_sim_image="sim@1", quiet=True)
    new, reason = mg_mod.use_prebuilt_process(manifest, **args)
    assert reason is None and [m["stage"] for m in new] == ["madgraph_generation"]
    new, reason = mg_mod.use_prebuilt_process(manifest, **dict(args, sim_image="sim@2"))
    assert new == manifest and "another sim image" in reason


def test_a_failed_download_falls_back_to_the_simple_process(tmp_path: Path) -> None:
    prod, process, manifest = _setup(tmp_path)
    unreachable = "http://127.0.0.1:9/madgraph_process.tgz"
    choice = _choose(tmp_path, prod, process, manifest, url=unreachable)
    assert choice.process == "simple" and not choice.prebuilt
    assert unreachable in choice.reason and "failed" in choice.reason
    assert list((tmp_path / "cache").iterdir()) == []
    assert not (tmp_path / "out").exists()
    choice = _choose(tmp_path, prod, process, manifest, url=unreachable, mode="compile")
    assert (choice.process, choice.prebuilt) == ("fxfx", False)


def test_another_url_is_still_checked_against_the_pinned_checksum(tmp_path: Path) -> None:
    prod, process, manifest = _setup(tmp_path)
    mirror = tmp_path / "mirror.tgz"
    mirror.write_bytes(b"compiled process")
    assert _choose(tmp_path, prod, process, manifest, url=mirror.as_uri()).prebuilt
    other = tmp_path / "other.tgz"
    other.write_bytes(b"compiled procesX")
    choice = _choose(tmp_path, prod, process, manifest, url=other.as_uri(), cache_dir=tmp_path / "cache2")
    assert choice.process == "simple" and "expected" in choice.reason


def test_a_corrupt_download_falls_back(tmp_path: Path) -> None:
    prod, process, manifest = _setup(tmp_path)
    (tmp_path / "published.tgz").write_bytes(b"truncated")
    choice = _choose(tmp_path, prod, process, manifest)
    assert choice.process == "simple" and "expected" in choice.reason
    assert list((tmp_path / "cache").iterdir()) == []


def test_a_download_larger_than_pinned_stops(tmp_path: Path) -> None:
    prod, process, manifest = _setup(tmp_path)
    (tmp_path / "published.tgz").write_bytes(b"compiled process" + b"x" * (3 << 20))
    choice = _choose(tmp_path, prod, process, manifest)
    assert choice.process == "simple" and "larger" in choice.reason
    assert list((tmp_path / "cache").iterdir()) == []


def test_a_broken_transfer_falls_back_and_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import http.client

    class Broken:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, n):
            raise http.client.IncompleteRead(b"comp")

    prod, process, manifest = _setup(tmp_path)
    monkeypatch.setattr(mg_mod.urllib.request, "urlopen", lambda url, timeout: Broken())
    choice = _choose(tmp_path, prod, process, manifest)
    assert choice.process == "simple" and choice.reason
    assert list((tmp_path / "cache").iterdir()) == []


def test_forced_simple_process_does_not_download(tmp_path: Path) -> None:
    prod, process, manifest = _setup(tmp_path)
    choice = _choose(tmp_path, prod, process, manifest, mode="simple")
    assert (choice.process, choice.prebuilt) == ("simple", False)
    assert mg_mod.choice_message(choice) is None
    assert not (tmp_path / "cache").exists()


def test_download_turned_off_compiles_the_fxfx_process(tmp_path: Path) -> None:
    prod, process, manifest = _setup(tmp_path)
    choice = _choose(tmp_path, prod, process, manifest, try_prebuilt=False)
    assert (choice.process, choice.prebuilt) == ("fxfx", False) and "turned off" in choice.reason
    (prod / INIT).write_text("campaign: docker_test\n")  # e.g. an older checkout without the extra jets
    assert _choose(tmp_path, prod, process, manifest, try_prebuilt=False).process == "custom"
    assert not (tmp_path / "cache").exists()
    assert _choose(tmp_path, prod, process, manifest, try_prebuilt=False, mode="simple").process == "simple"


def test_simple_manifest_points_the_madgraph_stages_at_the_simple_configs(tmp_path: Path) -> None:
    manifest = [
        {"stage": "madgraph_init", "config_path": "c/ttbar/madgraph_init_config.yaml"},
        {"stage": "madgraph_generation", "config_path": "c/ttbar/madgraph_generation_config.yaml"},
        {"stage": "pythia_generation", "config_path": "c/ttbar/pythia_config.yaml"},
    ]
    with pytest.raises(FileNotFoundError, match="madgraph_process='compile'"):
        mg_mod.simple_manifest(manifest, tmp_path)
    (tmp_path / "c/ttbar").mkdir(parents=True)
    for name in ("madgraph_init_config_simple.yaml", "madgraph_generation_config_simple.yaml"):
        (tmp_path / "c/ttbar" / name).write_text("version: v1_simple\nmg_generate_command: |\n  generate p p > t t~ [QCD]\n")
    new = mg_mod.simple_manifest(manifest, tmp_path)
    assert [m["config_path"] for m in new] == [
        "c/ttbar/madgraph_init_config_simple.yaml",
        "c/ttbar/madgraph_generation_config_simple.yaml",
        "c/ttbar/pythia_config.yaml",
    ]
    assert manifest[0]["config_path"].endswith("madgraph_init_config.yaml")


def test_resolve_mode() -> None:
    assert mg_mod.resolve_mode(None, environ={}) == "auto"
    assert mg_mod.resolve_mode(None, environ={"COLLIDERML_MADGRAPH_PROCESS": "Compile"}) == "compile"
    assert mg_mod.resolve_mode("simple", environ={"COLLIDERML_MADGRAPH_PROCESS": "compile"}) == "simple"
    with pytest.raises(ValueError, match="madgraph_process must be one of"):
        mg_mod.resolve_mode("fast", environ={})
    with pytest.raises(ValueError, match="COLLIDERML_MADGRAPH_PROCESS must be one of"):
        mg_mod.resolve_mode(None, environ={"COLLIDERML_MADGRAPH_PROCESS": "yes"})


def test_links_in_the_output_tree_are_not_followed(tmp_path: Path) -> None:
    prod, process, manifest = _setup(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    (out / "docker_test").symlink_to(elsewhere)
    with pytest.raises(mg_mod.UnsafeOutputError, match="not a plain directory"):
        _use(tmp_path, prod, process, manifest)
    assert list(elsewhere.iterdir()) == []

    # a link at the file itself is replaced, not written through
    out2 = tmp_path / "out2"
    (out2 / "docker_test" / "ttbar" / "v1").mkdir(parents=True)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    (out2 / "docker_test" / "ttbar" / "v1" / "madgraph_process.tgz").symlink_to(victim)
    new, choice = _use(tmp_path, prod, process, manifest, output_dir=out2)
    assert choice.prebuilt
    placed = out2 / "docker_test" / "ttbar" / "v1" / "madgraph_process.tgz"
    assert not placed.is_symlink() and placed.read_bytes() == b"compiled process"
    assert victim.read_text() == "keep"


def test_another_process_in_the_output_directory_is_left_alone(tmp_path: Path) -> None:
    prod, process, manifest = _setup(tmp_path)
    placed = tmp_path / "out" / "docker_test" / "ttbar" / "v1" / "madgraph_process.tgz"
    placed.parent.mkdir(parents=True)
    placed.write_bytes(b"compiled process")  # the same process, another copy
    assert _use(tmp_path, prod, process, manifest)[1].prebuilt
    placed.write_bytes(b"a process built elsewhere")
    with pytest.raises(mg_mod.UnsafeOutputError, match="another MadGraph process"):
        _use(tmp_path, prod, process, manifest)
    assert placed.read_bytes() == b"a process built elsewhere"


def test_count_hepmc_events(tmp_path: Path) -> None:
    import gzip

    path = tmp_path / "events.hepmc.gz"
    with gzip.open(path, "wb") as fh:
        fh.write(b"HepMC::Version 3\nE 0 1 2\nP 1\nE 1 1 2\nP 1\nEnd\n")
    assert mg_mod.count_hepmc_events(path) == 2


def test_channel_without_init_stage_is_untouched(tmp_path: Path) -> None:
    manifest = [{"stage": "pythia_generation", "config_path": "p.yaml"}]
    for mode in ("auto", "compile", "simple"):
        assert mg_mod.choose_process(
            manifest, mode=mode, try_prebuilt=True, channel="higgs_portal", processes={}, prod_root=tmp_path,
            output_dir=tmp_path, cache_dir=tmp_path, sim_image="a", pinned_sim_image="a") is None


def test_pinned_config_lists_a_ttbar_process_built_in_the_pinned_image() -> None:
    pinned = load_pipeline_config(environ={})
    process = pinned.madgraph_processes["ttbar"]
    assert process.url.startswith("https://")
    assert len(process.sha256) == 64 and len(process.init_config_sha256) == 64
    assert process.init_config == INIT
    assert process.size > 0 and process.build_inputs


def test_download_errors_carry_no_file_names_or_queries(tmp_path: Path) -> None:
    prod, process, manifest = _setup(tmp_path)
    missing = (tmp_path / "nowhere" / "p.tgz").as_uri() + "?token=EXAMPLE"
    choice = _choose(tmp_path, prod, process, manifest, url=missing)
    assert choice.process == "simple" and "EXAMPLE" not in choice.reason and "nowhere/p.tgz" in choice.reason
    assert mg_mod.display_url("http://host:notaport/x?token=1") == "<unparsable URL>"
    choice = _choose(tmp_path, prod, process, manifest, url="http://host:notaport/x?token=1")
    assert choice.process == "simple" and "token" not in choice.reason


def test_the_0_5_1_interface_accepts_per_run_configs_and_placement_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prod, process, manifest = _setup(tmp_path)
    out = tmp_path / "out"
    (out / "configs/0").mkdir(parents=True)
    run_manifest = []
    for stage in manifest:
        name = Path(stage["config_path"]).name
        (out / "configs/0" / name).write_bytes((prod / stage["config_path"]).read_bytes())
        run_manifest.append(dict(stage, config_path=f"/output/configs/0/{name}"))
    args = dict(channel="ttbar", processes={"ttbar": process}, prod_root=prod, output_dir=out,
                cache_dir=tmp_path / "cache", sim_image="sim@1", pinned_sim_image="sim@1", quiet=True)
    new, reason = mg_mod.use_prebuilt_process(run_manifest, **args)
    assert reason is None and [m["stage"] for m in new] == ["madgraph_generation"]

    def refuse(*a, **k):
        raise PermissionError("read-only")

    monkeypatch.setattr(mg_mod, "_place", refuse)
    new, reason = mg_mod.use_prebuilt_process(run_manifest, **dict(args, output_dir=out))
    assert new == run_manifest and "could not be put in place" in reason
