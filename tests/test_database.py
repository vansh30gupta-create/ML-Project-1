"""Unit tests for SQLite ER schema and privacy log operations."""

from pathlib import Path

from silentspeak.database import SilentSpeakDB


def test_database_er_lifecycle(tmp_path: Path) -> None:
    db = SilentSpeakDB(tmp_path / "test.db")
    try:
        db.set_setting("domain", "Hospital")
        assert db.get_setting("domain") == "Hospital"

        model_id = db.register_model_version("1.0.0", 0.92, "artifacts/models/silentspeak.onnx")
        assert db.get_latest_model_id() == model_id

        sample_id = db.register_training_sample("Hospital", "data/raw/Hospital/S01_1.npy", signer_code="S01")
        assert sample_id > 0

        sess_id = db.start_session("Hospital", model_id=model_id)
        db.log_translation(sess_id, "Hospital", 0.94)
        logs = db.get_recent_logs(10)
        assert len(logs) == 1
        assert logs[0]["label"] == "Hospital"

        db.clear_all_logs()
        assert db.get_recent_logs(10) == []
    finally:
        db.close()
