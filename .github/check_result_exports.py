"""Regression checks for filtered FASTA files and the web results download."""
import csv
import json
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bioautoml.homology import audit_repository_overlap
from bioautoml.results_download import results_zip
from bioautoml.sequence_names import register_sources, sequence_id, source_info
from bioautoml.test_overlap import export_filtered_fastas


class ResultExportTests(unittest.TestCase):
    def test_repository_exact_matches(self):
        with TemporaryDirectory() as tmp, patch('bioautoml.homology.search_sequences',
                                               side_effect=AssertionError('Unexpected MMseqs2 search')):
            root = Path(tmp)
            run = root / 'runs/run_1'
            (run / 'reports').mkdir(parents=True)
            train = root / 'train'
            train.mkdir()
            reference = train / 'reference.fasta'
            query = root / 'query.fasta'
            reference.write_text('>a\nATGC\n>b\natgc\n')
            query.write_text('>first\naugc\n>second\nATGC\n>reverse_complement\nGCAT\n>short\nATG\n')
            output = root / 'out'
            for kind, count in [('DNA/RNA', 2), ('Protein', 1)]:
                audit_repository_overlap(run, {'Predicted': query}, kind, 0, output)
                report = json.loads((output / 'overlap_report.json').read_text())
                self.assertEqual(report['test_samples'], 4)
                self.assertEqual(report['training_samples'], 2)
                self.assertEqual(report['exact_test_sequences'], count)
                self.assertIsNone(report['mmseqs_version'])
                with (output / 'overlap_matches.csv').open() as handle:
                    pairs = list(csv.DictReader(handle))
                self.assertEqual(len(pairs), 2 * count)
                self.assertTrue(all(row['exact'] == 'True' for row in pairs))

            (run / 'reports/sequence_sources.json').write_text(json.dumps({
                'source': {'split': 'train', 'output_name': 'pre_missing.fasta'}}))
            audit_repository_overlap(run, {'Predicted': query}, 'DNA/RNA', 0, root / 'incomplete')
            report = json.loads((root / 'incomplete/overlap_report.json').read_text())
            self.assertEqual(report['exact_status'], 'unavailable')
            self.assertNotIn('exact_test_sequences', report)

    def test_fasta_membership_keeps_headers_case_order_and_input_boundaries(self):
        for retained in (set(), {0, 2, 3}, set(range(4))):
            with self.subTest(retained=retained), TemporaryDirectory() as tmp:
                root = Path(tmp)
                labels = ['positive', 'negative']
                paths = [root / label / 'test.fasta' for label in labels]
                for path in paths:
                    path.parent.mkdir()
                    path.write_text('>repeated first header\naaGG\n>repeated second header\nccTT\n')
                register_sources(root, paths, labels, 'test')
                membership = root / 'reports/homology/test_filter_membership.csv'
                membership.parent.mkdir()
                expected = {}
                with membership.open('w', newline='') as handle:
                    writer = csv.writer(handle)
                    writer.writerow(['sequence_id', 'retained'])
                    for index, (path, label) in enumerate(zip(paths, labels)):
                        split = f'test_{label}'
                        source = source_info(path, split, root)
                        content = ''
                        for number, record in enumerate(path.read_text().split('>')[1:]):
                            keep = index * 2 + number in retained
                            writer.writerow([sequence_id(path, split, number, 'repeated', source=source), keep])
                            if keep:
                                content += '>' + record
                        expected[source['token'] + '.fasta'] = content
                (root / 'results').mkdir()
                export_filtered_fastas(root, paths, labels)
                actual = root / 'results/filtered_test_fastas'
                self.assertEqual({path.name: path.read_text() for path in actual.iterdir()}, expected)

    def test_zip_excludes_models_matrices_inputs_and_symlinks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = ['results/metrics/test_metrics.csv', 'results/predictions/test_predictions.csv',
                        'results/descriptors/selected_descriptors.csv', 'results/descriptors/feature_importance.tsv',
                        'results/filtered_test_fastas/positive.fasta', 'results/figures/test/plot.pdf',
                        'reports/homology/overlap_report.json', 'logs/pipeline.log', 'run.json', 'timings.csv']
            excluded = ['model/trained_model.sav', 'results/descriptors/best_train.csv',
                        'results/descriptors/best_test.csv', 'inputs/test.fasta', 'work/features/train.csv',
                        'results/unclassified.csv', 'job_archive.enc', 'job_salt.bin']
            for name in expected + excluded:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
            (root / 'reports/linked-model').symlink_to(root / 'model/trained_model.sav')
            (root / 'reports/linked-directory').symlink_to(root / 'work', target_is_directory=True)
            with ZipFile(BytesIO(results_zip(root))) as archive:
                self.assertCountEqual(archive.namelist(), expected)
                for name in expected:
                    self.assertEqual(archive.read(name).decode(), name)


if __name__ == '__main__':
    unittest.main()
