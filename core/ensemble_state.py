"""Immutable ensemble checkpoint manifests for NanoDiscover UG-TTT.

This module records ordinary PEFT adapter and optimizer artifacts per ensemble
member.  It deliberately contains no mLoRA/Tinker runtime types.  Actual
ensemble training can therefore use the same fail-closed provenance contract
regardless of whether members are processed sequentially or in parallel.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class EnsembleMemberState:
    member_index: int
    adapter_path: str
    adapter_sha256: str
    optimizer_state_dir: str
    parent_adapter_sha256: str | None = None


@dataclass(frozen=True)
class EnsembleCheckpoint:
    schema_version: str
    epoch: int
    member_count: int
    members: tuple[EnsembleMemberState, ...]

    @classmethod
    def build(
        cls,
        *,
        epoch: int,
        adapter_paths: list[str | Path],
        optimizer_state_dirs: list[str | Path],
        parent_adapter_sha256: list[str | None] | None = None,
    ) -> "EnsembleCheckpoint":
        if len(adapter_paths) < 2:
            raise ValueError("UG-TTT ensemble requires at least two members")
        if len(adapter_paths) != len(optimizer_state_dirs):
            raise ValueError("adapter and optimizer member counts must match")
        parents = parent_adapter_sha256 or [None] * len(adapter_paths)
        if len(parents) != len(adapter_paths):
            raise ValueError("parent adapter hash count must match member count")
        members = []
        for index, (adapter, optimizer, parent_hash) in enumerate(
            zip(adapter_paths, optimizer_state_dirs, parents, strict=True)
        ):
            adapter_dir = Path(adapter).resolve()
            weights = adapter_dir / "adapter_model.safetensors"
            optimizer_dir = Path(optimizer).resolve()
            if not weights.is_file():
                raise FileNotFoundError(f"member {index} adapter weights missing: {weights}")
            if not optimizer_dir.is_dir() or not (optimizer_dir / "optim_meta.pt").is_file():
                raise FileNotFoundError(f"member {index} optimizer state incomplete: {optimizer_dir}")
            digest = sha256_file(weights)
            if parent_hash is not None and digest == parent_hash:
                raise ValueError(f"member {index} adapter hash did not change from its parent")
            members.append(
                EnsembleMemberState(
                    member_index=index,
                    adapter_path=str(adapter_dir),
                    adapter_sha256=digest,
                    optimizer_state_dir=str(optimizer_dir),
                    parent_adapter_sha256=parent_hash,
                )
            )
        return cls(
            schema_version="nanodiscover-ug-ttt-ensemble-checkpoint/v1",
            epoch=int(epoch),
            member_count=len(members),
            members=tuple(members),
        )

    def validate_artifacts(self) -> None:
        if self.schema_version != "nanodiscover-ug-ttt-ensemble-checkpoint/v1":
            raise ValueError(f"unsupported ensemble checkpoint schema: {self.schema_version}")
        if self.member_count < 2 or self.member_count != len(self.members):
            raise ValueError("ensemble member count is invalid")
        if [member.member_index for member in self.members] != list(range(self.member_count)):
            raise ValueError("ensemble member indexes must be contiguous and ordered")
        hashes = []
        for member in self.members:
            weights = Path(member.adapter_path) / "adapter_model.safetensors"
            if not weights.is_file():
                raise FileNotFoundError(f"adapter weights missing during recovery: {weights}")
            actual = sha256_file(weights)
            if actual != member.adapter_sha256:
                raise ValueError(
                    f"adapter hash drift for member {member.member_index}: "
                    f"expected={member.adapter_sha256} actual={actual}"
                )
            optimizer = Path(member.optimizer_state_dir)
            if not optimizer.is_dir() or not (optimizer / "optim_meta.pt").is_file():
                raise FileNotFoundError(
                    f"optimizer state missing during recovery for member {member.member_index}: {optimizer}"
                )
            hashes.append(actual)
        if len(set(hashes)) != len(hashes):
            raise ValueError("ensemble contains duplicate adapter hashes; members are not independently identified")

    def write_atomic(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        temp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temp.replace(path)
        return path

    @classmethod
    def load(cls, path: str | Path, *, validate_artifacts: bool = True) -> "EnsembleCheckpoint":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        checkpoint = cls(
            schema_version=str(payload.get("schema_version") or ""),
            epoch=int(payload["epoch"]),
            member_count=int(payload["member_count"]),
            members=tuple(EnsembleMemberState(**member) for member in payload.get("members", [])),
        )
        if validate_artifacts:
            checkpoint.validate_artifacts()
        return checkpoint
