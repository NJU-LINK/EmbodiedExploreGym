"""Validate task contracts, local resources, and scored subtask definitions."""
import argparse
from ..paths import benchmark_root, configure_root
import csv
import json
from pathlib import Path
from .common import definitions, digest, read
from . import progress_scoring
from . import task_scoring


def check():
    with (benchmark_root() / 'data/manifest.tsv').open() as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        assert reader.fieldnames == ['index', 'scene', 'skill', 'task_file']
        manifest = list(reader)
    assert [int(r['index']) for r in manifest] == list(range(1, 308))
    defs = definitions()
    assert len(defs) == len(manifest) == 307
    assert {r['task_file'] for r in manifest} == {p.name for p in (benchmark_root() / 'data').glob('*.json')}
    resources = set()
    profiles = set()
    family_defaults = set()
    units = 0
    for row in manifest:
        path = benchmark_root() / 'data' / row['task_file']
        expected = f"{int(row['index']):03d}_{row['scene']}_{row['skill'].replace('-', '_')}"
        assert path.stem == expected
        doc = read(path)
        assert set(doc) <= {'schema_version', 'env_id', 'source_record', 'description',
                            'task_settings', 'npc_appearance_catalog', 'tasks',
                            'door_teleport_config'}, expected
        assert doc['schema_version'] == '1.0' and len(doc['tasks']) == 1
        assert doc['tasks'][0]['task_id'] == expected
        task = doc['tasks'][0]
        if task['evaluator'].get('profile'):
            profiles.add(task['evaluator']['profile'])
        else:
            family_defaults.add(task['task_family'])
        for key in ['source_record', 'door_teleport_config']:
            if doc.get(key):
                resource = (path.parent / doc[key]).resolve()
                assert resource.is_relative_to(benchmark_root()) and resource.is_file(), str(resource)
                resources.add(resource)
        record = read((path.parent / doc['source_record']).resolve())
        validation = task_scoring.validate_task_document(doc, record)
        assert validation['valid'], (expected, validation['errors'])
        d = defs[expected]
        assert set(d) == {'schema_version', 'task_id', 'task_type', 'scene',
                          'visibility', 'source', 'milestones'}, expected
        assert d['schema_version'] == '1.0' and d['task_id'] == expected
        assert d['scene'] == row['scene'] and d['task_type'] == row['skill'].replace('-', '_')
        assert d['visibility'] == 'evaluator_only_do_not_feed_to_agent'
        assert (benchmark_root() / 'subtasks' / d['source']['snapshot']).resolve() == path
        assert d['source']['task_sha256'] == digest(path)
        ids = {u['id'] for u in d['milestones']}
        assert len(ids) == len(d['milestones']) > 0
        for u in d['milestones']:
            assert set(u) == {'id', 'unit_type', 'title', 'parameters'}, (expected, u['id'])
            assert u['unit_type'] in progress_scoring.CONTRACTS
            assert isinstance(u['title'], str) and u['title'].strip()
            assert isinstance(u['parameters'], dict)
            if u['parameters'].get('door_configuration'):
                resource = (benchmark_root() / 'subtasks' / u['parameters']['door_configuration']).resolve()
                assert resource.is_relative_to(benchmark_root()) and resource.is_file(), str(resource)
                resources.add(resource)
        units += len(ids)
    assert units == 1383
    assert profiles == set(task_scoring.EVALUATOR_PROFILES), 'Unused or unsupported scoring profile'
    assert family_defaults == set(task_scoring.FAMILY_CONTRACTS), 'Unused or unsupported family default'
    aliases = read(Path(__file__).with_name('task_aliases.json'))
    assert len(aliases) == 307 and set(aliases.values()) == set(defs)
    assert resources == {p.resolve() for p in (benchmark_root() / 'envs').rglob('*.json')}, 'Unreferenced environment resource'
    assert len({digest(p) for p in resources}) == len(resources), 'Duplicate environment resource'
    for resource in resources:
        for point in read(resource).get('points', []):
            assert not {'player_image', 'top_image', 'player_images'} & point.keys()
    return dict(status='passed', tasks=len(manifest), scored_spans=units,
        scenes=len({r['scene'] for r in manifest}), task_types=len({r['skill'] for r in manifest}),
        environment_resources=len(resources))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark-root', type=Path)
    args = parser.parse_args()
    configure_root(args.benchmark_root)
    print(json.dumps(check(), indent=2))


if __name__ == '__main__':
    main()
