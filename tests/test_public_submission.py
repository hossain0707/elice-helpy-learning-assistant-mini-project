"""CPU-only publication checks; no model, tools, inference or training."""
import hashlib,json,re,statistics,unittest,warnings
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=ROOT/'submission/Helpy_LFM3_MD_NAJMUL_HOSSAIN.ipynb'

class PublicSubmissionTests(unittest.TestCase):
 def test_notebook_schema_and_code(self):
  n=nbformat.read(NOTEBOOK,as_version=4);nbformat.validate(n)
  cells=[c for c in n.cells if c.cell_type=='code'];self.assertEqual(len(cells),20)
  with warnings.catch_warnings():
   warnings.simplefilter('error')
   for c in cells:
    compile(c.source,'<public-notebook-cell>','exec');self.assertIsNotNone(c.execution_count)
    self.assertFalse(any(o.output_type=='error' for o in c.outputs))
 def test_private_worksheet_excluded(self):
  s=NOTEBOOK.read_text(encoding='utf-8');self.assertNotRegex(s,r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}')
  for marker in ['Issued assessment requirements (preserved)','AI Engineer Take-Home Assessment','_Write here:_']:self.assertNotIn(marker,s)
  self.assertNotRegex(s,r'\(\d+\s+pts\)')
 def test_checkpoint_hashes(self):
  m=json.loads((ROOT/'checkpoint_manifest.json').read_text(encoding='utf-8'));self.assertEqual(len(m['files']),6)
  for name,expected in m['files'].items():self.assertEqual(hashlib.sha256((ROOT/'selected_adapter'/name).read_bytes()).hexdigest(),expected)
 def test_fifteen_scores(self):
  rows=json.loads((ROOT/'evidence/evaluation/primary/scored_results.json').read_text(encoding='utf-8'))
  self.assertEqual(len(rows),15);self.assertEqual(sum(r['correct'] for r in rows),13)
  self.assertAlmostEqual(statistics.mean(.4*r['correct']+.2*r['format_ok']+.04*r['faithfulness']+.04*r['clarity'] for r in rows),.872,places=12)
 def test_package_manifest(self):
  m=json.loads((ROOT/'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
  for name,info in m.items():
   p=ROOT/name;self.assertTrue(p.resolve().is_relative_to(ROOT));self.assertTrue(p.is_file(),name)
   self.assertEqual(p.stat().st_size,info['size_bytes'],name);self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),info['sha256'],name)
 def test_reader_links(self):
  for p in [ROOT/'README.md',ROOT/'submission/README.md',ROOT/'docs/PUBLIC_SUBMISSION_UPDATE_20261208.md']:
   s=re.sub(r'```.*?```','',p.read_text(encoding='utf-8'),flags=re.S)
   for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',s):
    target=target.split('#',1)[0]
    if target and not re.match(r'^[a-z]+:',target):self.assertTrue((p.parent/target).exists(),str(p)+': '+target)

if __name__=='__main__':unittest.main()
