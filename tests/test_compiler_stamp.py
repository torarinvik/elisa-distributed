"""What the compiler wrote is written anew when the compiler changes or a source that it was made of, and only then."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar

ROOT = Path(__file__).resolve().parents[1]
# Stands in for the compiler: it notes what it was asked for, and writes that file.
PRODUCT = """#!/bin/sh
# {version}
while [ $# -gt 1 ]; do
    case $1 in
        -o | -header) echo "$2" >> "{log}"; echo "written by {version}" > "$2" ;;
    esac
    shift
done
if [ -x "{log}.meanwhile" ]; then "{log}.meanwhile"; fi
"""
TARGETS = ("build/transport.o", "build/elisa_group.h", "src/elisa_le_distributed/_launch")


@unittest.skipUnless(shutil.which("make"), "needs make")
class CompilerStampTests(unittest.TestCase):
    root: ClassVar[Path]

    @classmethod
    def setUpClass(cls) -> None:
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name, "a folder")
        cls.root.mkdir()
        for name in ("Makefile", "cross.mk"):
            shutil.copy(ROOT / name, cls.root)
        for name in ("src", "scripts"):
            shutil.copytree(ROOT / name, cls.root / name, ignore=shutil.ignore_patterns("*.py", "*.so", "*.dylib", "_launch*", "ridge_train", "__pycache__"))
        # Older than anything that is built from them.
        for source in cls.root.rglob("*.elisa"):
            os.utime(source, (0, 0))

    def setUp(self) -> None:
        shutil.rmtree(self.root / "build", ignore_errors=True)
        (self.root / "src/elisa_le_distributed/_launch").unlink(missing_ok=True)
        shutil.rmtree(self.root / "compiler", ignore_errors=True)
        self.log = self.root / "log"
        # A launcher and the program behind it, as the compiler's checkout has them, and an installed script that starts those.
        self.product = self.root / "compiler/bin/elisac-stage1"
        self.launcher = self.root / "compiler/scripts/elisac_stage1.sh"
        self.installed = self.root / "installed/elisac-stage1"
        self.release("one")
        self.script(self.launcher, f'#!/bin/sh\nexec "{self.product}" "$@"\n')
        self.script(self.installed, f'#!/bin/sh\nroot="{self.root}/compiler"\nexec "$root/scripts/elisac_stage1.sh" "$@"\n')

    def script(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)

    def release(self, version: str) -> None:
        self.script(self.product, PRODUCT.format(version=version, log=self.log))

    def built(self, compiler: Path | str) -> set[str]:
        """What the compiler wrote while make brought the targets up to date."""
        self.log.write_text("")
        subprocess.run(["make", f"ELISAC={compiler}", "CORE=no-learn", *TARGETS], cwd=self.root, check=True, capture_output=True, timeout=60)
        return set(self.log.read_text().split())

    def test_a_changed_compiler_builds_anew_and_the_same_one_does_not(self) -> None:
        everything = set(TARGETS)
        for compiler in (self.launcher, self.installed):
            with self.subTest(compiler=compiler.parent.name):
                self.release(f"first for {compiler.parent.name}")
                self.assertEqual(self.built(compiler), everything)
                self.assertEqual(self.built(compiler), set())
                # The same program, installed once more, is no other compiler.
                self.release(f"first for {compiler.parent.name}")
                self.assertEqual(self.built(compiler), set())
                self.release(f"second for {compiler.parent.name}")
                self.assertEqual(self.built(compiler), everything)
                self.assertEqual(self.built(compiler), set())

    def test_an_edit_builds_what_includes_the_file(self) -> None:
        self.built(self.launcher)
        for source, reached in (("messages", TARGETS), ("launch", TARGETS[2:]), ("ridge_train", ())):
            with self.subTest(source=source):
                path = self.root / f"src/native/{source}.elisa"
                text = path.read_text()
                self.addCleanup(path.write_text, text)
                path.write_text(text + "# edited\n")
                self.assertEqual(self.built(self.launcher), set(reached))
                self.assertEqual(self.built(self.launcher), set())
                # Put back at once, in the second in which the build ended.
                path.write_text(text)
                self.assertEqual(self.built(self.launcher), set(reached))
                self.assertEqual(self.built(self.launcher), set())

    def test_an_edit_while_the_compiler_runs_is_built_next(self) -> None:
        self.built(self.launcher)
        path = self.root / "src/native/messages.elisa"
        text = path.read_text()
        self.addCleanup(path.write_text, text)
        meanwhile = self.log.with_name("log.meanwhile")
        self.addCleanup(meanwhile.unlink)
        # The edit comes when the source was read, and before what is made of it is finished.
        self.script(meanwhile, f'#!/bin/sh\necho "# edited again" >> "{path}"\n')
        path.write_text(text + "# edited\n")
        self.assertEqual(self.built(self.launcher), set(TARGETS))
        self.script(meanwhile, "#!/bin/sh\n")
        self.assertEqual(self.built(self.launcher), set(TARGETS))
        self.assertEqual(self.built(self.launcher), set())

    def test_an_object_or_a_header_that_is_missing_is_written_with_the_other(self) -> None:
        self.built(self.launcher)
        for missing in TARGETS[:2]:
            with self.subTest(missing=missing):
                (self.root / missing).unlink()
                self.assertEqual(self.built(self.launcher), set(TARGETS[:2]))
                self.assertEqual(self.built(self.launcher), set())

    def test_what_was_built_before_there_were_stamps_goes_by_the_time_of_the_sources(self) -> None:
        self.built(self.launcher)
        shutil.rmtree(self.root / "build/sources")
        self.assertEqual(self.built(self.launcher), set())
        shutil.rmtree(self.root / "build/sources")
        path = self.root / "src/native/messages.elisa"
        later = time.time() + 2
        os.utime(path, (later, later))
        self.addCleanup(os.utime, path, (0, 0))
        self.assertEqual(self.built(self.launcher), set(TARGETS))

    def test_sources_that_the_compiler_names_count_too(self) -> None:
        provenance = self.product.with_name("elisac-stage1.provenance.json")
        provenance.write_text('{\n  "source_revision": "a",\n  "built_at": 1\n}\n')
        self.built(self.launcher)
        provenance.write_text('{\n  "source_revision": "a",\n  "built_at": 2\n}\n')
        self.assertEqual(self.built(self.launcher), set())
        provenance.write_text('{\n  "source_revision": "b",\n  "built_at": 2\n}\n')
        self.assertEqual(self.built(self.launcher), set(TARGETS))

    def test_builds_started_together_do_not_disturb_each_other(self) -> None:
        for version in range(5):
            self.release(f"together {version}")
            command = ["make", f"ELISAC={self.launcher}", "build/compiler"]
            # Each stands alone, also where a make runs these tests.
            alone = {name: value for name, value in os.environ.items() if name not in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL")}
            makes = [subprocess.Popen(command, cwd=self.root, env=alone, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                     for _ in range(8)]
            self.assertEqual([make.communicate(timeout=60)[1] for make in makes], [""] * len(makes))
            self.assertEqual([path.name for path in self.root.glob("build/compiler*")], ["compiler"])

    def test_without_a_compiler_what_was_built_stays(self) -> None:
        self.built(self.launcher)
        self.assertEqual(self.built("no-such-compiler"), set())
        (self.root / "build/compiler").unlink()
        self.assertEqual(self.built("no-such-compiler"), set())


class RuleTests(unittest.TestCase):
    def test_every_file_that_the_compiler_writes_depends_on_the_stamp(self) -> None:
        """The recipes that call the compiler, by its name or by a variable that holds the command for another system."""
        text = "\n".join((ROOT / name).read_text() for name in ("Makefile", "cross.mk")).replace("\\\n", " ")
        rules = re.findall(r"^([^\s#:=][^:=\n]*):(?!=)([^\n]*)\n((?:\t[^\n]*\n)+)", text, re.MULTILINE)
        commands = r'"\$\(ELISAC\)" .*-emit |\$\((?:MACHINE_ELISA|CROSS_COMPILE)\)'
        compiled = {target: needs for target, needs, recipe in rules if re.search(commands, recipe)}
        self.assertGreater(len(compiled), 25)
        self.assertEqual([target for target, needs in compiled.items() if not needs.endswith(" $(COMPILER_STAMP)")], [])


if __name__ == "__main__":
    unittest.main()
