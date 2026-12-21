from configparser import ConfigParser
import importlib.util
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = (
    "tutorials-e2e-distributed-pytorch-image-"
    "e2e-object-classification-distributed-pytorch.yml"
)


def action_references(text):
    return re.findall(r"^\s*(?:-\s*)?uses:\s+([^\s#]+)", text, re.MULTILINE)


class WorkflowActionPinTests(unittest.TestCase):
    def assert_pinned(self, text):
        references = action_references(text)
        self.assertTrue(references)
        for reference in references:
            if not reference.startswith("./"):
                self.assertRegex(reference, r"^[^@]+@[0-9a-f]{40}$")

    def test_affected_workflows_and_composite_use_immutable_actions(self):
        for path in (
            ".github/workflows/code-quality.yml",
            ".github/workflows/code-quality-python.yml",
            ".github/workflows/docs.yml",
            ".github/workflows/" + WORKFLOW,
            ".github/actions/upload-artifact/action.yml",
        ):
            with self.subTest(path=path):
                self.assert_pinned((ROOT / path).read_text(encoding="utf-8"))

    def test_regeneration_preserves_pinned_tutorial_actions(self):
        spec = importlib.util.spec_from_file_location(
            "tutorial_workflow_generator", ROOT / "tutorials" / "readme.py"
        )
        generator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generator)
        config = ConfigParser()
        config.read(ROOT / "tutorials" / "notebooks_config.ini")
        name = "e2e-object-classification-distributed-pytorch"
        folder = "e2e-distributed-pytorch-image"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".github" / "workflows").mkdir(parents=True)
            target = root / "tutorials" / folder
            target.mkdir(parents=True)
            shutil.copyfile(
                ROOT / "tutorials" / folder / (name + ".ipynb"),
                target / (name + ".ipynb"),
            )
            previous = Path.cwd()
            try:
                os.chdir(root / "tutorials")
                generator.write_notebook_workflow(
                    str(Path(folder) / (name + ".ipynb")),
                    name,
                    folder,
                    folder,
                    True,
                    config,
                )
            finally:
                os.chdir(previous)
            generated = (root / ".github" / "workflows" / WORKFLOW).read_text()
            self.assert_pinned(generated)
            checked_in = (ROOT / ".github" / "workflows" / WORKFLOW).read_text()
            self.assertEqual(
                action_references(generated), action_references(checked_in)
            )
            self.assertIn('python-version: "3.11"', generated)
            self.assertIn("runs-on: ubuntu-24.04", generated)


if __name__ == "__main__":
    unittest.main()
