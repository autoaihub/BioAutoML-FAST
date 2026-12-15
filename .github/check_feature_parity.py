"""Check that saved-model inference uses the same feature inputs as training."""
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import igraph
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'App' / 'utils')]
import engineering
import feature_extraction as web
from bioautoml.execution import run_path


class FeatureParityTests(unittest.TestCase):
    def test_same_deterministic_graph_script(self):
        with TemporaryDirectory() as tmp:
            selected = Path(tmp) / 'selected.csv'
            selected.write_text('ComplexNetworks\n1\n')
            inputs = [('input', 'class')]
            with patch.object(web, 'run_feature_commands') as web_run:
                web.extract_aminoacid_features(inputs, ['ComplexNetworks'], tmp)
            with patch.object(engineering, 'prepare_test_fastas', return_value=inputs), \
                    patch.object(engineering, 'run_feature_commands') as cli_run, \
                    patch.object(engineering, 'save_selected_test'):
                engineering.feature_extraction_aminoacid_test([], [], selected, [], tmp)

            def script(launcher):
                launcher.assert_called_once()
                return dict(launcher.call_args.args[0])['ComplexNetworks'][1]

            self.assertEqual(script(web_run), script(cli_run))
            scores = runpy.run_path(str(ROOT / script(web_run)))['hits_scores']
            # An even cycle has tied leading eigenvalues. All vertices are equivalent.
            np.testing.assert_array_equal(scores(igraph.Graph.Ring(8)), np.ones(8))

    def test_csv_values_survive_web_export(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'sample.csv'
            source.write_text('nameseq,x,y,label\nrow1,8.450747927979015e-13,0.10,A\nrow2,1.2,,B\n')
            columns = ['sample__y', 'sample__x']
            for job in ('cli', 'web'):
                Path(run_path(root / job, 'feat_extraction')).mkdir(parents=True)
            engineering.save_selected_test([source], columns, root / 'cli')
            web.save_selected_test([source], {'column_train': columns},
                                   run_path(root / 'web', 'feat_extraction'), root / 'web')

            def read(job):
                return pd.read_csv(run_path(root / job, 'best_descriptors', 'best_test.csv'))

            pd.testing.assert_frame_equal(read('cli'), read('web'), check_exact=True)


if __name__ == '__main__':
    unittest.main()
