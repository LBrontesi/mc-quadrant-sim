import logging

from mc_quadrants import native


def test_unloadable_configured_library_is_reported(tmp_path, monkeypatch, caplog):
    bogus = tmp_path / "_native_sim.so"
    bogus.write_bytes(b"not a shared library")
    monkeypatch.setenv("MC_NATIVE_SIM_LIB", str(bogus))
    monkeypatch.setattr(native, "_LIBRARY", None)

    with caplog.at_level(logging.WARNING, logger="mc_quadrants.native"):
        native._load_library()

    assert any(str(bogus) in record.getMessage() for record in caplog.records)
