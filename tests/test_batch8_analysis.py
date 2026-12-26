import json
from pathlib import Path
import tempfile
import unittest
from tools.analyze_batch8 import analyze


class TestBatch8Analysis(unittest.TestCase):
    def test_paired_delta_and_resumed_time_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for seed in range(5):
                for batch in (4,8):
                    folder=root/f'ttt_s{seed}_b{batch}'
                    folder.mkdir()
                    spec=dict(seed=seed,model=dict(mixer='ttt_linear'),
                              train=dict(batch_size=batch,grad_accum=16//batch,lr=.0015),
                              train_sha256='train',val_sha256='val',tokenizer_sha256='tok')
                    (folder/'spec.json').write_text(json.dumps(spec))
                    (folder/'metrics.jsonl').write_text(json.dumps(dict(step=1000,val_loss=3+seed*.01+(.005 if batch==8 else 0))))
                    (folder/'timing.json').write_text(json.dumps(dict(seconds=100 if batch==4 else 50,resumed=seed==0)))
            report=analyze(root)
            self.assertEqual(report['pairs'],5)
            self.assertAlmostEqual(report['mean_nll_change'],.005)
            self.assertTrue(report['within_proposed_margin'])
            self.assertEqual(report['runtime_pairs'],4)
            self.assertEqual(report['median_runtime_speedup'],2)


if __name__=='__main__': unittest.main()
