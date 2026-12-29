"""Fixed identities and input contracts for the V1 offline protocol."""
import hashlib
import json
import platform
import sqlite3
from pathlib import Path

PROTOCOL = 'ANN-INDEPENDENT-RUNTIME-V1'
DATASET = PROTOCOL + '-MOCK-37-16'
VERSION = 1
SCORER = 'synthetic-exact-integer-v1'
PROVIDER = 'deterministic-synthetic-v1'
LAYERS = ('plan', 'solve', 'verify')
ATTEMPTS = CAPACITY = 3
PROFILES = ('addition', 'dependency', 'constraints', 'hybrid')
ENTRY = 'scripts/run_ann_v1.py'
ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'ANN-INDEPENDENT-RUNTIME-V1-SOURCE-MANIFEST.json'


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()




def splits(profile='addition'):
    if profile not in PROFILES:
        raise ValueError('Unknown synthetic profile.')

    def rows(prefix, size, start):
        values = []
        for index in range(size):
            a, b = start + index, 2 + index % 5
            row = {'id': f'synthetic-{prefix}-{index:02}', 'profile': profile,
                   'a': a, 'b': b, 'target': a + b}
            if profile != 'addition':
                row.update(task_type=profile,
                            required_edge=(['main', 'review'] if profile == 'dependency' else
                                           ['main', 'review'] if profile == 'hybrid' else None),
                            required_memory=(['retain-blue', 'audit-green'] if profile == 'hybrid' else
                                             ['retain-blue'] if profile == 'constraints' else []),
                            forbidden_memory=(['stale-red'] if profile == 'hybrid' else
                                              ['old-cache'] if profile == 'constraints' else []),
                            verify_limit=None)
                target = a * b if profile == 'dependency' else a + b
                row['target'] = min(target, row['verify_limit']) if row['verify_limit'] is not None else target
            values.append(row)
        return values
    result = {'adaptation': rows('adapt', 37, 1), 'gate': rows('gate', 16, 101)}
    return result


def build_manifest(timestamp):
    sources = [ROOT / 'src/__init__.py', ROOT / ENTRY, *Path(__file__).parent.glob('*.py')]
    return {'protocol': PROTOCOL, 'runtime_version': VERSION, 'entry': ENTRY,
            'python': platform.python_version(), 'dependencies': {'sqlite': sqlite3.sqlite_version},
            'scorer': SCORER, 'dataset': DATASET,
            'split_digest': digest({profile: splits(profile) for profile in PROFILES}),
            'provider': PROVIDER, 'build_timestamp': timestamp,
            'profiles': {name: digest(splits(name)) for name in PROFILES},
            'files': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sources}}


def identity(profile='addition'):
    if profile not in PROFILES:
        raise ValueError('Unknown synthetic profile.')
    raw = MANIFEST.read_bytes()
    manifest = json.loads(raw)
    if manifest != build_manifest(manifest['build_timestamp']):
        raise ValueError('V1 source manifest or execution environment mismatch.')
    return {'protocol': PROTOCOL, 'runtime_version': VERSION, 'dataset': DATASET + ':' + profile,
            'split_digest': manifest['profiles'][profile], 'scorer': SCORER, 'provider': PROVIDER,
            'mode': 'mock', 'source_manifest_digest': hashlib.sha256(raw).hexdigest(),
            'gate': {'complete_coverage': True, 'minimum_gain': 1},
            'max_attempts_per_layer': ATTEMPTS, 'pool_capacity': CAPACITY}
