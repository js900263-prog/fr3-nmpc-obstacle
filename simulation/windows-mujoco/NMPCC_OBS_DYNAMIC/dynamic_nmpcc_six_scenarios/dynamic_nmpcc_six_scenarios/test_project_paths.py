"""Windows와 같은 폴더 배치를 임시 디렉터리에 만들어 경로 선택만 검증."""
import tempfile
from pathlib import Path
import unittest
from project_paths import resolve_xml,XML_NAME

class PathTests(unittest.TestCase):
    def test_original_sibling_priority_then_local_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);project=base/'NMPCC_OBS_DYNAMIC'
            script=project/'dynamic_nmpcc_step1_integrated'/'step3'/'run.py'
            script.parent.mkdir(parents=True);script.touch()
            sibling=base/'NMPCC_OBS'/'assets'/XML_NAME
            local=project/'assets'/XML_NAME
            for p in (sibling,local):p.parent.mkdir(parents=True,exist_ok=True);p.touch()
            self.assertEqual(resolve_xml(start=script),sibling.resolve())
            sibling.unlink()
            self.assertEqual(resolve_xml(start=script),local.resolve())
            local.unlink()
            with self.assertRaises(FileNotFoundError):resolve_xml(start=script)
    def test_explicit_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'custom.xml';path.touch()
            self.assertEqual(resolve_xml(str(path)),path.resolve())
            with self.assertRaises(FileNotFoundError):resolve_xml(str(path)+'missing')
