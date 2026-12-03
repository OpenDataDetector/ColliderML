"""Unit tests for :mod:`colliderml.simulate.madgraph` (MadGraph process choice and download)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List

import pytest
import yaml

from colliderml.simulate import madgraph as mg_mod
from colliderml.simulate.config import MadGraphProcess, load_pipeline_config

DIR = "configs_development/docker_test/ttbar"
INIT = f"{DIR}/madgraph_init_config.yaml"
GEN = f"{DIR}/madgraph_generation_config.yaml"
INIT_SIMPLE = f"{DIR}/madgraph_init_config_simple.yaml"
GEN_SIMPLE = f"{DIR}/madgraph_generation_config_simple.yaml"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _setup(tmp_path: Path, payload: bytes = b"compiled process") -> tuple:
    """A checkout with FxFx and simple configs, the process built from it, and the known config hashes."""
    prod = tmp_path / "prod"
    (prod / DIR).mkdir(parents=True)
    where = {"campaign": "docker_test", "dataset": "ttbar", "version": "v1", "common": {"output_base_dir": "/output"}}
    (prod / INIT).write_text(yaml.safe_dump(dict(where, mg_generate_command="generate p p > t t~ [QCD]\nadd process p p > t t~ j [QCD]\n")))
    (prod / GEN).write_text(yaml.safe_dump(dict(where, events=50)))
    (prod / INIT_SIMPLE).write_text(yaml.safe_dump(dict(where, version="v1_simple", mg_generate_command="generate p p > t t~ [QCD]\n")))
    (prod / GEN_SIMPLE).write_text(yaml.safe_dump(dict(where, version="v1_simple", events=10)))
    source = tmp_path / "published.tgz"
    source.write_bytes(payload)
    builder = prod / "scripts" / "simulation" / "madgraph_init.py"
    builder.parent.mkdir(parents=True)
    builder.write_text("# builder\n")
    h = lambda rel: _sha((prod / rel).read_bytes())  # noqa: E731
    process = MadGraphProcess(url=source.as_uri(), sha256=_sha(payload), size=len(payload), init_config=INIT,
                              init_config_sha256=h(INIT),
                              build_inputs={"scripts/simulation/madgraph_init.py": h("scripts/simulation/madgraph_init.py")})
    known = {"ttbar": {"fxfx": {"madgraph_init": h(INIT), "madgraph_generation": h(GEN)},
                       "simple": {"madgraph_init": h(INIT_SIMPLE), "madgraph_generation": h(GEN_SIMPLE)}}}
    manifest: List[Dict[str, str]] = [
        {"stage": "madgraph_init", "config_path": INIT},
        {"stage": "madgraph_generation", "config_path": GEN},
        {"stage": "pythia_generation", "config_path": f"{DIR}/pythia_config.yaml"},
    ]
    return prod, process, known, manifest


def _choose(tmp_path: Path, setup: tuple, **kw):
    prod, process, known, manifest = setup
    args = dict(mode="auto", try_prebuilt=True, channel="ttbar", processes={"ttbar": process}, known_configs=known,
                prod_root=prod, output_dir=tmp_path / "out", cache_dir=tmp_path / "cache", sim_image="sim@1",
                pinned_sim_image="sim@1", quiet=True)
    args.update(kw)
    return mg_mod.choose_process(manifest, **args)


def _use(tmp_path: Path, setup: tuple, **kw):
    """Choose, and place the process if it is the prebuilt one: (manifest, choice)."""
    choice = _choose(tmp_path, setup, **kw)
    if choice.prebuilt:
        return mg_mod.place_prebuilt(choice.manifest, choice, kw.get("output_dir", tmp_path / "out")), choice
    return choice.manifest, choice


def _configs(choice) -> List[str]:
    return [m["config_path"] for m in choice.manifest if m["stage"].startswith("madgraph")]


def test_compiled_process_replaces_the_init_stage(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    new, choice = _use(tmp_path, setup)
    assert (choice.process, choice.prebuilt, choice.reason) == ("fxfx", True, None)
    assert mg_mod.choice_message(choice) is None
    assert [m["stage"] for m in new] == ["madgraph_generation", "pythia_generation"]
    placed = tmp_path / "out" / "docker_test" / "ttbar" / "v1" / "madgraph_process.tgz"
    assert placed.read_bytes() == b"compiled process"
    assert (tmp_path / "cache" / f"{setup[1].sha256}.tgz").is_file()
    assert set(choice.metadata()["config_sha256"]) == {"madgraph_init", "madgraph_generation"}
    # second run: from the cache, even with the source gone
    (tmp_path / "published.tgz").unlink()
    new, choice = _use(tmp_path, setup, output_dir=tmp_path / "out2")
    assert choice.prebuilt and len(new) == 2


def test_nothing_is_written_to_the_output_directory_before_placing(tmp_path: Path) -> None:
    choice = _choose(tmp_path, _setup(tmp_path))
    assert choice.prebuilt and not (tmp_path / "out").exists()


@pytest.mark.parametrize("change", ["image", "init", "generation", "builder", "channel"])
def test_a_mismatch_falls_back_to_the_simple_process(tmp_path: Path, change: str) -> None:
    setup = _setup(tmp_path)
    prod = setup[0]
    kw = {}
    if change == "image":
        kw["sim_image"] = "sim@2"
    elif change == "init":
        (prod / INIT).write_text((prod / INIT).read_text() + "mg_model: sm\n")
    elif change == "generation":
        (prod / GEN).write_text((prod / GEN).read_text().replace("v1", "v1_simple"))
    elif change == "builder":
        (prod / "scripts/simulation/madgraph_init.py").write_text("# changed builder\n")
    else:
        kw["processes"] = {}
    choice = _choose(tmp_path, setup, **kw)
    assert (choice.process, choice.prebuilt) == ("simple", False) and choice.reason
    assert _configs(choice) == [INIT_SIMPLE, GEN_SIMPLE]
    assert not (tmp_path / "cache").exists()
    message = mg_mod.choice_message(choice)
    assert message.startswith("warning:") and choice.reason in message
    assert "46" in message and "53" in message and "62" in message and "compile" in message
    # with the opt-in, the checkout's own configs are compiled, labelled by their hashes
    choice = _choose(tmp_path, setup, mode="compile", **kw)
    expected = "custom" if change in ("init", "generation") else "fxfx"
    assert (choice.process, choice.prebuilt) == (expected, False) and choice.reason
    assert _configs(choice) == [INIT, GEN]
    assert ("hours" if expected == "fxfx" else "custom") in mg_mod.choice_message(choice)


def test_simple_configs_that_differ_from_the_pinned_ones_are_custom(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    (setup[0] / INIT_SIMPLE).write_text((setup[0] / INIT_SIMPLE).read_text() + "mg_definitions: define p = g\n")
    for mode in ("simple", "auto"):
        choice = _choose(tmp_path, setup, mode=mode, sim_image="sim@2")
        assert (choice.process, choice.prebuilt) == ("custom", False)
        assert _configs(choice) == [INIT_SIMPLE, GEN_SIMPLE]
        assert "custom" in mg_mod.choice_message(choice)


def test_custom_configs_with_another_output_base_compile(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    for rel in (INIT, GEN):
        cfg = yaml.safe_load((setup[0] / rel).read_text())
        cfg["common"]["output_base_dir"] = "/output/processes"
        (setup[0] / rel).write_text(yaml.safe_dump(cfg))
    choice = _choose(tmp_path, setup, mode="compile")
    assert (choice.process, choice.prebuilt) == ("custom", False) and _configs(choice) == [INIT, GEN]


@pytest.mark.parametrize("url", [
    "http://user:pw@127.0.0.1:9/p.tgz?token=SECRET#frag",
    "http://host:notaport/x?token=SECRET",
    "//mirror.example/a?token=SECRET",
    "file:///nowhere/SECRET/p.tgz?token=SECRET",
])
def test_download_failures_name_no_url(tmp_path: Path, url: str) -> None:
    choice = _choose(tmp_path, _setup(tmp_path), url=url)
    assert choice.process == "simple" and choice.reason.startswith("the download failed (")
    for word in ("SECRET", "user", "pw", "frag", "mirror", "nowhere", "127.0.0.1"):
        assert word not in choice.reason
    assert list((tmp_path / "cache").iterdir()) == []


def test_tls_and_cache_errors_name_no_host_or_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ssl

    setup = _setup(tmp_path)

    def tls(url, timeout):
        raise mg_mod.urllib.error.URLError(ssl.SSLCertVerificationError(1, "hostname 'SECRET.example' mismatch"))

    monkeypatch.setattr(mg_mod.urllib.request, "urlopen", tls)
    choice = _choose(tmp_path, setup)
    assert choice.process == "simple" and choice.reason == "the download failed (TLS error)"
    monkeypatch.undo()
    blocker = tmp_path / "SECRETfile"
    blocker.write_text("not a directory")
    for mode in ("auto", "compile"):
        choice = _choose(tmp_path, setup, mode=mode, cache_dir=blocker / "madgraph")
        assert not choice.prebuilt and "(cache: " in choice.reason and "SECRET" not in choice.reason


def test_download_process_keeps_its_0_5_1_signature(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from dataclasses import replace

    process = _setup(tmp_path)[1]
    assert mg_mod.download_process(process, tmp_path / "cache", quiet=True).read_bytes() == b"compiled process"
    secret = replace(process, url=process.url + "?token=SECRET")
    with pytest.raises(mg_mod.DownloadError):
        mg_mod.download_process(secret, tmp_path / "cache2")
    assert "from the configured URL" in capsys.readouterr().out
    (tmp_path / "SECRETfile").write_text("not a directory")
    with pytest.raises(mg_mod.DownloadError, match="cache: ") as err:
        mg_mod.download_process(process, tmp_path / "SECRETfile" / "x")
    assert "SECRET" not in str(err.value)


def test_a_failed_download_falls_back_to_the_simple_process(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    unreachable = "http://127.0.0.1:9/madgraph_process.tgz"
    choice = _choose(tmp_path, setup, url=unreachable)
    assert choice.process == "simple" and not choice.prebuilt and "download failed" in choice.reason
    assert not (tmp_path / "out").exists()
    choice = _choose(tmp_path, setup, url=unreachable, mode="compile")
    assert (choice.process, choice.prebuilt) == ("fxfx", False)


def test_another_url_is_still_checked_against_the_pinned_checksum(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    mirror = tmp_path / "mirror.tgz"
    mirror.write_bytes(b"compiled process")
    assert _choose(tmp_path, setup, url=mirror.as_uri()).prebuilt
    other = tmp_path / "other.tgz"
    other.write_bytes(b"compiled procesX")
    choice = _choose(tmp_path, setup, url=other.as_uri(), cache_dir=tmp_path / "cache2")
    assert choice.process == "simple" and "expected" in choice.reason


def test_a_corrupt_download_falls_back(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    (tmp_path / "published.tgz").write_bytes(b"truncated")
    choice = _choose(tmp_path, setup)
    assert choice.process == "simple" and "expected" in choice.reason
    assert list((tmp_path / "cache").iterdir()) == []


def test_a_download_larger_than_pinned_stops(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    (tmp_path / "published.tgz").write_bytes(b"compiled process" + b"x" * (3 << 20))
    choice = _choose(tmp_path, setup)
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

    setup = _setup(tmp_path)
    monkeypatch.setattr(mg_mod.urllib.request, "urlopen", lambda url, timeout: Broken())
    choice = _choose(tmp_path, setup)
    assert choice.process == "simple" and "broke off" in choice.reason
    assert list((tmp_path / "cache").iterdir()) == []


def test_forced_simple_process_does_not_download(tmp_path: Path) -> None:
    choice = _choose(tmp_path, _setup(tmp_path), mode="simple")
    assert (choice.process, choice.prebuilt) == ("simple", False)
    assert _configs(choice) == [INIT_SIMPLE, GEN_SIMPLE]
    assert mg_mod.choice_message(choice) is None
    assert not (tmp_path / "cache").exists()


def test_download_turned_off_compiles_the_checkout_configs(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    choice = _choose(tmp_path, setup, try_prebuilt=False)
    assert (choice.process, choice.prebuilt) == ("fxfx", False) and "turned off" in choice.reason
    (setup[0] / INIT).write_text("campaign: docker_test\n")  # e.g. an older checkout without the extra jets
    assert _choose(tmp_path, setup, try_prebuilt=False).process == "custom"
    assert not (tmp_path / "cache").exists()
    assert _choose(tmp_path, setup, try_prebuilt=False, mode="simple").process == "simple"


def test_a_checkout_without_simple_configs_stops(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    (setup[0] / GEN_SIMPLE).unlink()
    with pytest.raises(FileNotFoundError, match="madgraph_process='compile'"):
        _choose(tmp_path, setup, sim_image="sim@2")
    assert _choose(tmp_path, setup, sim_image="sim@2", mode="compile").process == "fxfx"


def test_resolve_mode() -> None:
    assert mg_mod.resolve_mode(None, environ={}) == "auto"
    assert mg_mod.resolve_mode(None, environ={"COLLIDERML_MADGRAPH_PROCESS": "Compile"}) == "compile"
    assert mg_mod.resolve_mode("simple", environ={"COLLIDERML_MADGRAPH_PROCESS": "compile"}) == "simple"
    with pytest.raises(ValueError, match="madgraph_process must be one of"):
        mg_mod.resolve_mode("fast", environ={})
    with pytest.raises(ValueError, match="COLLIDERML_MADGRAPH_PROCESS must be one of"):
        mg_mod.resolve_mode(None, environ={"COLLIDERML_MADGRAPH_PROCESS": "yes"})


def test_links_in_the_output_tree_are_not_followed(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    (out / "docker_test").symlink_to(elsewhere)
    with pytest.raises(mg_mod.UnsafeOutputError, match="not a plain directory"):
        _use(tmp_path, setup)
    assert list(elsewhere.iterdir()) == []

    # a link at the file itself is replaced, not written through
    out2 = tmp_path / "out2"
    (out2 / "docker_test" / "ttbar" / "v1").mkdir(parents=True)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    (out2 / "docker_test" / "ttbar" / "v1" / "madgraph_process.tgz").symlink_to(victim)
    new, choice = _use(tmp_path, setup, output_dir=out2)
    assert choice.prebuilt
    placed = out2 / "docker_test" / "ttbar" / "v1" / "madgraph_process.tgz"
    assert not placed.is_symlink() and placed.read_bytes() == b"compiled process"
    assert victim.read_text() == "keep"


def test_another_process_in_the_output_directory_is_left_alone(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    placed = tmp_path / "out" / "docker_test" / "ttbar" / "v1" / "madgraph_process.tgz"
    placed.parent.mkdir(parents=True)
    placed.write_bytes(b"compiled process")  # the same process, another copy
    assert _use(tmp_path, setup)[1].prebuilt
    placed.write_bytes(b"a process built elsewhere")
    with pytest.raises(mg_mod.UnsafeOutputError, match="another MadGraph process"):
        _use(tmp_path, setup)
    assert placed.read_bytes() == b"a process built elsewhere"


def test_placement_without_directory_descriptors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Native Windows has no dir_fd operations: the process is still placed, links still refused."""
    monkeypatch.setattr(mg_mod, "_HAS_DIR_FD", False)
    setup = _setup(tmp_path)
    new, choice = _use(tmp_path, setup)
    placed = tmp_path / "out" / "docker_test" / "ttbar" / "v1" / "madgraph_process.tgz"
    assert choice.prebuilt and placed.read_bytes() == b"compiled process"
    assert _use(tmp_path, setup)[1].prebuilt  # the same process again
    placed.write_bytes(b"a process built elsewhere")
    with pytest.raises(mg_mod.UnsafeOutputError, match="another MadGraph process"):
        _use(tmp_path, setup)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "out3").mkdir()
    (tmp_path / "out3" / "docker_test").symlink_to(elsewhere)
    with pytest.raises(mg_mod.UnsafeOutputError, match="not a plain directory"):
        _use(tmp_path, setup, output_dir=tmp_path / "out3")
    assert list(elsewhere.iterdir()) == []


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
            manifest, mode=mode, try_prebuilt=True, channel="higgs_portal", processes={}, known_configs={},
            prod_root=tmp_path, output_dir=tmp_path, cache_dir=tmp_path, sim_image="a", pinned_sim_image="a") is None


def test_pinned_config_lists_the_ttbar_process_and_its_configs() -> None:
    pinned = load_pipeline_config(environ={})
    process = pinned.madgraph_processes["ttbar"]
    assert process.url.startswith("https://")
    assert len(process.sha256) == 64 and process.size > 0 and process.build_inputs
    assert process.init_config == INIT
    known = pinned.madgraph_configs["ttbar"]
    assert set(known) == {"fxfx", "simple"}
    for stages in known.values():
        assert set(stages) == {"madgraph_init", "madgraph_generation"}
        assert all(len(sha) == 64 for sha in stages.values())
    # the download is used only with the fxfx init config it was built from
    assert known["fxfx"]["madgraph_init"] == process.init_config_sha256
