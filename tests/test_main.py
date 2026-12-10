import json, subprocess, sys, tempfile, unittest
from pathlib import Path
from main import analyze, parse_json

class ProjectTests(unittest.TestCase):
    def test_result_01(self):
        self.assertEqual(analyze({'logprob_millionths': [0]}), {'tokens': 1, 'mean_nll': 0.0, 'perplexity': 1.0})

    def test_result_02(self):
        self.assertEqual(analyze({'logprob_millionths': [-1000000]}), {'tokens': 1, 'mean_nll': 1.0, 'perplexity': 2.718282})

    def test_result_03(self):
        self.assertEqual(analyze({'logprob_millionths': [0, -2000000]}), {'tokens': 2, 'mean_nll': 1.0, 'perplexity': 2.718282})

    def test_result_04(self):
        self.assertEqual(analyze({'logprob_millionths': [-2000000]}), {'tokens': 1, 'mean_nll': 2.0, 'perplexity': 7.389056})

    def test_result_05(self):
        self.assertEqual(analyze({'logprob_millionths': [-500000]}), {'tokens': 1, 'mean_nll': 0.5, 'perplexity': 1.648721})

    def test_result_06(self):
        self.assertEqual(analyze({'logprob_millionths': [0, 0, 0]}), {'tokens': 3, 'mean_nll': 0.0, 'perplexity': 1.0})

    def test_invalid_01(self):
        with self.assertRaises(ValueError): analyze({'logprob_millionths': []})

    def test_invalid_02(self):
        with self.assertRaises(ValueError): analyze({'logprob_millionths': [1]})

    def test_invalid_03(self):
        with self.assertRaises(ValueError): analyze({'logprob_millionths': [-100000001]})

    def test_invalid_04(self):
        with self.assertRaises(ValueError): analyze({'logprob_millionths': [True]})

    def test_cli_demo(self):
        run=subprocess.run([sys.executable,'main.py','examples/input.json'],capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(run.stdout),json.loads(Path('examples/output.json').read_text()))

    def test_cli_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.json'; path.write_text('{')
            run=subprocess.run([sys.executable,'main.py',str(path)],capture_output=True,text=True)
            self.assertEqual(run.returncode,2)

    def test_duplicate_json_key(self):
        with self.assertRaises(ValueError): parse_json('{"a":1,"a":2}')
