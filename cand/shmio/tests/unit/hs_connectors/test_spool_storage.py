"""Generated hidden states spool through tmpfs when asked for /tmp."""

from argparse import Namespace

from hs_connectors import transfer


def test_tmp_path_maps_under_tmpfs(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "_TMPFS_ROOT", str(tmp_path))

    spooled = transfer._spool_storage_path("/tmp/hs")

    assert spooled == str(tmp_path / transfer._TMPFS_SUBDIR / "hs")


def test_non_tmp_path_is_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "_TMPFS_ROOT", str(tmp_path))

    assert transfer._spool_storage_path("/var/hs") == "/var/hs"


def test_file_backend_spools_to_tmpfs(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "_TMPFS_ROOT", str(tmp_path))

    config = transfer.FileBackend.build_kv_transfer_config(
        Namespace(hidden_states_path="/tmp/hs")
    )

    assert config["kv_connector_extra_config"]["shared_storage_path"] == str(
        tmp_path / transfer._TMPFS_SUBDIR / "hs"
    )
