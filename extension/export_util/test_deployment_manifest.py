# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license in LICENSE.

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from executorch.extension.export_util.deployment_manifest import (
    build_deployment_manifest,
    verify_deployment_manifest,
)


class TestDeploymentManifest(unittest.TestCase):
    def test_deterministic_artifacts_and_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pte, ptd = root / "model.pte", root / "weights.ptd"
            pte.write_bytes(b"program")
            ptd.write_bytes(b"weights")
            plans = [
                SimpleNamespace(name=name, inputs=[], outputs=[], values=[], delegates=[])
                for name in ("prefill", "decode")
            ]
            manager = SimpleNamespace(program=SimpleNamespace(version=1, execution_plan=plans))
            manifest = build_deployment_manifest(manager, pte, [ptd])
            self.assertEqual([m["name"] for m in manifest["methods"]], ["decode", "prefill"])
            self.assertEqual(manifest, build_deployment_manifest(manager, pte, [ptd]))
            self.assertEqual(verify_deployment_manifest(json.loads(json.dumps(manifest)), root), [])
            ptd.write_bytes(b"changed")
            self.assertEqual(verify_deployment_manifest(manifest, root), ["weights.ptd"])
            pte.unlink()
            self.assertEqual(verify_deployment_manifest(manifest, root), ["model.pte", "weights.ptd"])

    def test_invalid_artifact_name(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = {"schema_version": 1, "artifacts": [{"name": "../escape"}]}
            with self.assertRaises(ValueError):
                verify_deployment_manifest(manifest, directory)
