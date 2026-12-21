import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'add_one.sass'


class CliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, success=True):
        result = subprocess.run(
            [sys.executable, '-m', 'hopper_sass', *args], cwd=self.root,
            capture_output=True, text=True,
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(result.stderr)
            self.assertNotIn('Traceback', result.stderr)

    def freeze_example(self):
        self.cli('asm', EXAMPLE, '-o', 'original.cubin')
        self.cli('disasm', 'original.cubin', '-o', 'frozen.sass')
        return (self.root / 'frozen.sass').read_text(encoding='utf-8')

    def test_roundtrip(self):
        text = self.freeze_example()
        self.assertIn('.entry add_one', text)
        self.assertIn('.attr KPARAM_INFO', text)
        self.assertIn('BRA `(.L_70)', text)
        self.cli('asm', 'frozen.sass', '-T', 'original.cubin', '-o', 'rebuilt.cubin')
        original = (self.root / 'original.cubin').read_bytes()
        self.assertTrue(original.startswith(b'\x7fELF'))
        self.assertEqual((self.root / 'rebuilt.cubin').read_bytes(), original)
        self.cli('roundtrip', 'original.cubin')

    def test_edit_immediate(self):
        text = self.freeze_example()
        edited = text.replace('IADD3 R4, R4, 0x1, RZ', 'IADD3 R4, R4, 0x2, RZ')
        self.assertNotEqual(text, edited)
        (self.root / 'edited.sass').write_text(edited, encoding='utf-8')
        self.cli('asm', 'edited.sass', '-T', 'original.cubin', '-o', 'edited.cubin')
        self.assertNotEqual((self.root / 'original.cubin').read_bytes(),
                            (self.root / 'edited.cubin').read_bytes())
        self.cli('disasm', 'edited.cubin', '-o', 'actual.sass')
        self.assertEqual((self.root / 'actual.sass').read_text(encoding='utf-8'), edited)

    def test_invalid_inputs(self):
        (self.root / 'bad.sass').write_text('.entry unfinished\n', encoding='utf-8')
        self.cli('asm', 'bad.sass', '-o', 'bad.cubin', success=False)
        self.assertFalse((self.root / 'bad.cubin').exists())
        self.cli('disasm', EXAMPLE, '-o', 'invalid.sass', success=False)
        self.cli('roundtrip', EXAMPLE, success=False)
