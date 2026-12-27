"""Replay a full mock study and extension, including a second invocation."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import importlib
import sys
import longer
from test_collect import fake


class ExtensionTest(unittest.TestCase):
    def test_checkpoint_reuse(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            calls=[]
            def fixture(call):
                calls.append((call["round"],call["listener"]))
                return fake(call)
            for mode in ["run","verify","run"]:
                sys.path.insert(0,str(Path(__file__).resolve().parent))
                base=importlib.reload(longer.base)
                l=importlib.reload(longer)
                l.DATA=Path(tmp)/"live"
                l.EXTRA=Path(tmp)/"extension"
                l.EXTRA.mkdir(exist_ok=True)
                (l.EXTRA/"forecast.csv").write_text(l.table())
                original=base.c.collect
                try:
                    base.c.collect=lambda *args: original(*args,dispatch=fixture)
                    l.execute(mode)
                finally:
                    base.c.collect=original
                self.assertEqual(len(calls),1400)
                self.assertEqual(len(set(calls)),1400)
            sys.path.insert(0,str(Path(__file__).resolve().parent))
            importlib.reload(longer.base)


if __name__=="__main__":
    unittest.main()
