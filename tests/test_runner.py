"""Check runtime integration and resumption without starting Unreal Engine."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from embodied_explore_bench import run
from embodied_explore_bench.paths import benchmark_root


class RunnerTests(unittest.TestCase):
    def args(self, **overrides):
        values = dict(scene=None, task_type=None, task_id=None, shard_index=0, num_shards=1,
                      output=Path('/tmp/example-run'), port=8103, gpu_id=0,
                      width=480, height=360, max_steps=100)
        values.update(overrides)
        return argparse.Namespace(**values)

    def test_shards_cover_307_tasks_without_overlap(self):
        shards = [run.jobs_for(self.args(shard_index=i, num_shards=3)) for i in range(3)]
        ids = [job['task_id'] for shard in shards for job in shard]
        self.assertEqual(len(ids), 307)
        self.assertEqual(len(set(ids)), 307)

    def test_released_resources_override_runtime_defaults(self):
        job = run.jobs_for(self.args())[0]
        env = run.worker_env(self.args(), {'LOAD_TOOLS_ENV': '1', 'DOOR_TELEPORT_CONFIG': 'auto'},
                             job, Path('/tmp/example-run/episode'))
        self.assertEqual(env['LOAD_TOOLS_ENV'], '0')
        self.assertEqual(env['RECORD_FILE'], str(job['record']))
        self.assertEqual(env['DOOR_TELEPORT_CONFIG'], str(job['doors']))
        self.assertEqual(env['DUMMY_AGENT_POINT'], job['dummy'])
        self.assertEqual(env['VISUAL_INPUT'], '1')
        self.assertEqual(env['EWB_ENABLE_SAM2_DEPTH_NAV'], '1')

    def test_resume_keeps_completed_failure_but_retries_execution_error(self):
        job = run.jobs_for(self.args())[0]
        with tempfile.TemporaryDirectory() as temp:
            attempt = Path(temp)
            (attempt / 'task.json').write_bytes(job['task_file'].read_bytes())
            (attempt / 'trajectory.jsonl').write_text('{"pose": [0, 0, 0]}\n')
            run.write(attempt / 'execution.json', {'returncode': 0, 'inputs': job['signature']})
            result = dict(task_id=job['task_id'], status='max_steps_exceeded', environment_error=None)
            run.write(attempt / 'result.json', result)
            self.assertTrue(run.completed(attempt, job))
            result['status'] = 'environment_error'
            run.write(attempt / 'result.json', result)
            self.assertFalse(run.completed(attempt, job))
            result['status'] = 'success'
            run.write(attempt / 'result.json', result)
            self.assertTrue(run.completed(attempt, job))
            run.write(attempt / 'execution.json', {'returncode': 6, 'inputs': job['signature']})
            self.assertFalse(run.completed(attempt, job))

    def test_dataset_changes_invalidate_resumption(self):
        job = run.jobs_for(self.args())[0]
        with tempfile.TemporaryDirectory() as temp:
            attempt = Path(temp)
            (attempt / 'task.json').write_bytes(job['task_file'].read_bytes())
            (attempt / 'trajectory.jsonl').write_text('{}\n')
            run.write(attempt / 'execution.json', {'returncode': 0, 'inputs': job['signature']})
            run.write(attempt / 'result.json', {'task_id': job['task_id'], 'status': 'success'})
            changed = {**job, 'signature': {**job['signature'], 'record': 'changed'}}
            self.assertFalse(run.completed(attempt, changed))

    def test_env_file_is_parsed_without_shell_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / '.env'
            config.write_text('EMBODIED_LLM_MODEL="my-model"\nEMBODIED_LLM_API_KEY=\'$(do-not-run)\'\n')
            env = run.load_env(config)
            self.assertEqual(env['EMBODIED_LLM_MODEL'], 'my-model')
            self.assertEqual(env['EMBODIED_LLM_API_KEY'], '$(do-not-run)')

    def test_rejects_unknown_task_and_outside_resource(self):
        with self.assertRaises(ValueError):
            run.jobs_for(self.args(task_id=['nonexistent']))
        with self.assertRaises(ValueError):
            run.resource(benchmark_root() / 'data/example.json', '../README.md')

    def test_end_to_end_resume_and_model_isolation_with_fake_runtime(self):
        job = run.jobs_for(self.args())[0]
        def launch(command, cwd, env, log):
            attempt = Path(env['RUN_DIR'])
            self.assertEqual(command[-1], job['task_id'])
            self.assertEqual(env['EMBODIED_LLM_API_KEY'], 'test-secret')
            (attempt / 'trajectory.jsonl').write_text('{}\n')
            run.write(attempt / 'result.json', {'task_id': job['task_id'], 'status': 'max_steps_exceeded'})
            return 0
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / '.env'
            config.write_text('EMBODIED_LLM_MODEL=example\nEMBODIED_LLM_API_KEY=test-secret\n')
            argv = ['eeb-run', '--gym-root', temp, '--output', str(root / 'out'), '--gpu-id', '0',
                    '--env-file', str(config), '--task-id', job['task_id']]
            with patch.object(run, 'preflight'), patch.object(run, 'runtime_signature', return_value={}), \
                    patch.object(run, 'run_child', side_effect=launch) as child, patch('sys.argv', argv):
                run.main()
                self.assertEqual(child.call_count, 1)
                argv.append('--resume')
                run.main()
                self.assertEqual(child.call_count, 1)
                result = next((root / 'out').rglob('result.json'))
                run.write(result, {'task_id': job['task_id'], 'status': 'environment_error'})
                run.main()
                self.assertEqual(child.call_count, 2)
                self.assertNotIn('test-secret', (root / 'out/run_config.json').read_text())
                config.write_text('EMBODIED_LLM_MODEL=different-model\n')
                with self.assertRaises(SystemExit) as caught:
                    run.main()
                self.assertEqual(caught.exception.code, 2)



class RuntimeTests(unittest.TestCase):
    def setUp(self):
        import sys
        self.root = Path(__file__).resolve().parents[1]
        self.inserted = [str(self.root / 'tools/scene_recorder/agents'), str(self.root / 'tools/scene_recorder')]
        for path in reversed(self.inserted):
            sys.path.insert(0, path)

    def tearDown(self):
        import sys
        for path in self.inserted:
            sys.path.remove(path)

    def test_baseline_tool_visibility_and_sam2(self):
        from basic_navmesh_llm_agent import basic_navmesh_tool_schemas
        from task_runtime_options import task_tool_schemas
        tools = basic_navmesh_tool_schemas()
        names = {s['function']['name'] for s in tools}
        self.assertTrue({'go_to', 'navigate_forward', 'get_pos', 'observe_sweep',
                         'navigate_to_segmented_target', 'talk_to_npc', 'report_to_npc', 'finish_task'} <= names)
        self.assertFalse({'start_skill', 'record_point', 'record_route_anchor', 'move_forward'} & names)
        restricted = task_tool_schemas({'evaluator': {'profile': 'spatial_memory_return_v2'}}, tools)
        restricted_names = {s['function']['name'] for s in restricted}
        self.assertNotIn('go_to', restricted_names)
        self.assertNotIn('navigate_to_segmented_target', restricted_names)

    def test_all_npc_replies_use_released_dialogue(self):
        from npc_dialogue import ScriptedNpcDialogue
        for job in run.jobs_for(RunnerTests().args()):
            task = run.read(job['task_file'])['tasks'][0]
            dialogue = ScriptedNpcDialogue(task)
            for npc in task.get('npc_setup', []):
                if npc.get('dialogue', {}).get('on_interact'):
                    answer = dialogue.ask(npc.get('alias') or npc.get('spawn_point') or npc.get('name'))['answer']
                    self.assertEqual(answer, npc['dialogue']['on_interact'])

    def test_model_transport_initializes_without_a_request(self):
        from embodied_llm_agent import OpenAICompatibleLLM
        with patch.dict('os.environ', {'EEB_TEST_KEY': 'test-only'}):
            model = OpenAICompatibleLLM(model='example-model', api_base='http://127.0.0.1:1/v1',
                                    api_key_env='EEB_TEST_KEY', max_tokens=4096, temperature=0.2,
                                    top_p=0.9, timeout=1, api_mode='responses', sdk_max_retries=0,
                                    step_timeout_retries=0, step_timeout_retry_delay=0, trust_env_proxy=False)
        model.client.close()


if __name__ == '__main__':
    unittest.main()
