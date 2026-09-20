import json

import pytest

from core.ensemble_state import EnsembleCheckpoint


def make_member(tmp_path, index, content):
    adapter = tmp_path / f"member{index}" / "adapter"
    optimizer = tmp_path / f"member{index}" / "optimizer_state"
    adapter.mkdir(parents=True)
    optimizer.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(content)
    (optimizer / "optim_meta.pt").write_bytes(b"meta")
    return adapter, optimizer


def test_ensemble_checkpoint_round_trip_and_recovery_validation(tmp_path):
    a0, o0 = make_member(tmp_path, 0, b"member-zero")
    a1, o1 = make_member(tmp_path, 1, b"member-one")
    checkpoint = EnsembleCheckpoint.build(
        epoch=3,
        adapter_paths=[a0, a1],
        optimizer_state_dirs=[o0, o1],
    )
    path = checkpoint.write_atomic(tmp_path / "ensemble.json")
    payload = json.loads(path.read_text())
    assert payload["member_count"] == 2
    assert [member["member_index"] for member in payload["members"]] == [0, 1]
    restored = EnsembleCheckpoint.load(path)
    assert restored == checkpoint


def test_ensemble_checkpoint_detects_tampered_adapter_and_missing_optimizer(tmp_path):
    a0, o0 = make_member(tmp_path, 0, b"member-zero")
    a1, o1 = make_member(tmp_path, 1, b"member-one")
    checkpoint = EnsembleCheckpoint.build(epoch=0, adapter_paths=[a0, a1], optimizer_state_dirs=[o0, o1])
    path = checkpoint.write_atomic(tmp_path / "ensemble.json")
    (a1 / "adapter_model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash drift"):
        EnsembleCheckpoint.load(path)
    (a1 / "adapter_model.safetensors").write_bytes(b"member-one")
    (o1 / "optim_meta.pt").unlink()
    with pytest.raises(FileNotFoundError, match="optimizer state missing"):
        EnsembleCheckpoint.load(path)


def test_ensemble_checkpoint_rejects_duplicate_and_parent_identical_members(tmp_path):
    a0, o0 = make_member(tmp_path, 0, b"same")
    a1, o1 = make_member(tmp_path, 1, b"same")
    checkpoint = EnsembleCheckpoint.build(epoch=0, adapter_paths=[a0, a1], optimizer_state_dirs=[o0, o1])
    with pytest.raises(ValueError, match="duplicate adapter hashes"):
        checkpoint.validate_artifacts()
    parent_hash = checkpoint.members[0].adapter_sha256
    with pytest.raises(ValueError, match="did not change"):
        EnsembleCheckpoint.build(
            epoch=1,
            adapter_paths=[a0, a1],
            optimizer_state_dirs=[o0, o1],
            parent_adapter_sha256=[parent_hash, None],
        )


def test_ensemble_checkpoint_requires_at_least_two_complete_members(tmp_path):
    a0, o0 = make_member(tmp_path, 0, b"member-zero")
    with pytest.raises(ValueError, match="at least two"):
        EnsembleCheckpoint.build(epoch=0, adapter_paths=[a0], optimizer_state_dirs=[o0])
