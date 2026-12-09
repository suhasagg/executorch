# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license in LICENSE.
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from executorch.extension.export_util.utils import save_pte_program


class TestSavePteFailure(unittest.TestCase):
    def test_missing_parent_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                save_pte_program(Mock(), "model", str(Path(directory) / "missing"))

    def test_writer_failure_raises(self):
        program = Mock()
        program.write_to_file.side_effect = OSError("write failed")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(OSError, "write failed"):
                save_pte_program(program, "model", directory)
        program.write_tensor_data_to_file.assert_not_called()

    def test_external_data_failure_raises(self):
        program = Mock()
        program.write_tensor_data_to_file.side_effect = OSError("external data failed")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(OSError, "external data failed"):
                save_pte_program(program, "model", directory)

    def test_success_returns_path(self):
        program = Mock()
        with tempfile.TemporaryDirectory() as directory:
            path = save_pte_program(program, "model", directory)
            self.assertEqual(Path(path), Path(directory) / "model.pte")
            self.assertTrue(Path(path).exists())
            program.write_tensor_data_to_file.assert_called_once_with(outdir=directory)
