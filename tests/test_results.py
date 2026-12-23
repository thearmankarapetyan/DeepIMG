import ast
import math
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import report
import run


class Results(unittest.TestCase):
    def test_natural(self):
        raw = report.read("natural.csv")
        self.assertEqual(len(raw), 3800)
        self.assertTrue(all(math.isfinite(float(x[k])) for x in raw for k in report.METRICS))
        data = report.natural()
        self.assertEqual(len(data), 32)
        for method, task, psnr in [("DDiff","hdr",24.16), ("DDiff","inpaint_box",21.13),
                                   ("DAPS","phase_retrieval",20.15)]:
            self.assertAlmostEqual(data[method, "imagenet", task][1][0], psnr, places=2)

    def test_ultrasound(self):
        self.assertEqual(len(report.read("ultrasound.csv")), 42)
        values = report.paired()
        self.assertAlmostEqual(values["DDiff","bmode"][1], 7.20, places=2)
        self.assertAlmostEqual(values["DAPS","rf"][1], 8.22, places=2)
        for x in report.read("ultrasound.csv"):
            if x["subset"] == "no_reference":
                self.assertFalse(x["recon_psnr"])
                self.assertTrue(math.isfinite(float(x["recon_cnr"])))
        for filename, n in [("controls.csv",88), ("attention.csv",48), ("finetuning.csv",55),
                            ("blinddps.csv",4)]:
            self.assertEqual(len(report.read(filename)), n)

    def test_report(self):
        self.assertEqual(report.markdown().encode("utf8"), (report.RESULTS/"README.md").read_bytes())

    def test_table_widths(self):
        for path in [ROOT/"README.md", *ROOT.glob("docs/*.md"), report.RESULTS/"README.md"]:
            width = None
            for line in path.read_text(encoding="utf8").splitlines():
                if line.startswith("|"):
                    width = width or line.count("|")
                    self.assertEqual(line.count("|"), width, f"{path}: {line}")
                else:
                    width = None

    def test_tasks(self):
        self.assertEqual(len(run.DDIFF), 16)
        self.assertEqual(len(run.DAPS), 16)
        for ds in ["ffhq", "imagenet"]:
            for task in report.TASKS:
                row = run.selection("ddiff", ds, task)
                self.assertEqual(row["num_runs"], 5 if task == "phase_retrieval" else 1)
                self.assertIn("num_runs=" + ("4" if task == "phase_retrieval" else "1"),
                              run.DAPS[ds + "/" + task])
        for method, task in [("ddiff","inpaint_box"), ("daps","hdr"), ("blinddps","motion_deblur")]:
            subprocess.run([sys.executable, str(ROOT/"scripts/run.py"), method, "ffhq", task,
                            "--dry-run"], check=True, stdout=subprocess.PIPE)

    def test_sources(self):
        for folder in ("experiments", "scripts", "methods"):
            for path in (ROOT/folder).rglob("*.py"):
                ast.parse(path.read_text(encoding="utf8"), filename=str(path))


if __name__ == "__main__":
    unittest.main()
