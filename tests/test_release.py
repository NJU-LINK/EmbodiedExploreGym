"""Dataset access and metric behavior after package installation."""
import os
from pathlib import Path
import tempfile
import unittest

from embodied_explore_bench.data import load_manifest, load_task, task_path
from embodied_explore_bench.evaluation.aggregate import aggregate
from embodied_explore_bench.evaluation.check_dataset import check
from embodied_explore_bench.evaluation.common import definitions
from embodied_explore_bench.paths import benchmark_root, configure_root


class ReleaseTests(unittest.TestCase):
    def tearDown(self):
        configure_root(None)

    def test_all_tasks_and_resources_validate(self):
        self.assertEqual(check()['tasks'], 307)

    def test_dataset_access_outside_checkout(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                manifest = load_manifest()
                self.assertEqual(len(manifest), 307)
                task_id = Path(manifest[0]['task_file']).stem
                self.assertEqual(load_task(task_id)['tasks'][0]['task_id'], task_id)
            finally:
                os.chdir(previous)

    def test_explicit_dataset_root(self):
        expected = benchmark_root()
        configure_root(expected)
        self.assertEqual(benchmark_root(), expected)
        self.assertEqual(len(load_manifest(root=expected)), 307)

    def test_filters_accept_both_task_type_spellings(self):
        underscored = load_manifest(scene='hospital', task_type='deliver_report')
        hyphenated = load_manifest(scene='hospital', task_type='deliver-report')
        self.assertTrue(underscored)
        self.assertEqual(underscored, hyphenated)
        self.assertTrue(all(row['scene'] == 'hospital' for row in underscored))

    def test_task_path_cannot_escape_data(self):
        with self.assertRaises(ValueError):
            task_path({'task_file': '../subtasks/example.json'})

    def test_progress_weights_tasks_equally(self):
        ordered = sorted(definitions().values(), key=lambda d: len(d['milestones']))
        chosen = [ordered[0], ordered[-1]]
        rows = []
        for definition in chosen:
            units = {u['id']: 'failed' for u in definition['milestones']}
            units[definition['milestones'][0]['id']] = 'completed'
            rows.append({'task_id': definition['task_id'], 'task_success': False, 'units': units})
        report = aggregate(rows, [d['task_id'] for d in chosen])['summary']
        expected = 100 * sum(1 / len(d['milestones']) for d in chosen) / len(chosen)
        self.assertAlmostEqual(report['gcs'], expected)
        self.assertEqual(report['success_rate'], 0)

    def test_unknown_scores_remain_unscored(self):
        task_id = next(iter(definitions()))
        report = aggregate([], [task_id])['summary']
        self.assertIsNone(report['success_rate'])
        self.assertIsNone(report['gcs'])
        self.assertEqual(report['unscored_tasks'], 1)
        self.assertEqual(report['sr_bounds'], [0, 100])
        self.assertEqual(report['gcs_bounds'], [0, 100])


if __name__ == '__main__':
    unittest.main()
