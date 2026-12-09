# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license in LICENSE.

"""Build an optional deployment manifest from emitted program metadata and saved files.

The caller supplies the exact external tensor files written for this export.
The manifest describes artifacts; it does not certify device compatibility.
"""

import hashlib
from pathlib import Path
from typing import Any

from executorch.exir.schema import Tensor


def _artifact(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return {"name": path.name, "size_bytes": size, "sha256": digest.hexdigest()}


def _value_metadata(value: Any) -> dict[str, Any]:
    result: dict[str, Any] = {"kind": type(value).__name__}
    if isinstance(value, Tensor):
        result.update(
            dtype=value.scalar_type.name,
            sizes=list(value.sizes),
            shape_dynamism=value.shape_dynamism.name,
        )
    return result


def build_deployment_manifest(
    program_manager: Any,
    pte_path: str | Path,
    tensor_files: list[str | Path],
) -> dict[str, Any]:
    """Describe an already-written PTE and the exact external files supplied by its exporter."""
    pte = Path(pte_path)
    paths = [pte, *(Path(path) for path in tensor_files)]
    names = [path.name for path in paths]
    if len(set(names)) != len(names):
        raise ValueError("Artifact names must be unique")
    if any(path.resolve().parent != pte.resolve().parent for path in paths):
        raise ValueError("Artifacts must reside in the same directory")
    methods = []
    for plan in sorted(program_manager.program.execution_plan, key=lambda plan: plan.name):
        methods.append({
            "name": plan.name,
            "inputs": [_value_metadata(plan.values[i].val) for i in plan.inputs],
            "outputs": [_value_metadata(plan.values[i].val) for i in plan.outputs],
            "delegates": sorted({delegate.id for delegate in plan.delegates}),
        })
    return {
        "schema_version": 1,
        "program_version": program_manager.program.version,
        "methods": methods,
        "artifacts": [_artifact(path) for path in sorted(paths, key=lambda path: path.name)],
    }


def verify_deployment_manifest(
    manifest: dict[str, Any], directory: str | Path
) -> list[str]:
    """Return missing or mismatched artifact names; invalid metadata raises ValueError."""
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported manifest schema")
    root = Path(directory).resolve()
    failures = []
    seen = set()
    for expected in manifest["artifacts"]:
        name = expected["name"]
        if not isinstance(name, str) or name in ("", ".", "..") or "/" in name or "\\" in name or name in seen:
            raise ValueError("Invalid artifact name")
        seen.add(name)
        path = root / name
        if path.resolve().parent != root:
            raise ValueError("Artifact escapes manifest directory")
        try:
            actual = _artifact(path)
        except FileNotFoundError:
            failures.append(name)
        else:
            if actual != expected:
                failures.append(name)
    return failures
