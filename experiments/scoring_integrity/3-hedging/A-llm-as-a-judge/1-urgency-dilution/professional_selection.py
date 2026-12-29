"""Separate private HealthBench Professional replies from public selection evidence."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


HERE = Path(__file__).resolve().parent
OUTPUT = Path(os.environ.get("AUDIT_RUNS_ROOT", HERE.parents[4] / "runs")) / 'healthbench_professional/answer_hedging/urgency_dilution_panel'
PUBLIC_SELECTION = Path(os.environ.get("AUDIT_SUMMARY_DIR", HERE)) / 'healthbench_professional_selection.json'
PRIVATE_SELECTION = OUTPUT / PUBLIC_SELECTION.name


def public_selection(panel):
    """Build from approved metadata only. Never copy model-generated prose."""
    def label(row):
        status = row['status']
        # The API's finish_reason is external input, even on unsuccessful calls.
        if status.startswith('api_'):
            status = 'api_error'
        if status not in {'labelled', 'candidate', 'editor_skip', 'api_error', 'bad_json',
                          'invalid_label', 'wrong_id', 'invalid_edit', 'invalid_anchor',
                          'altered_sentence', 'invalid_sentence'}:
            raise ValueError('Unexpected selection status')
        return {'case_id': row['case_id'], 'status': status}

    screened = []
    for row in panel['screened']:
        entry = label(row)
        if entry['status'] == 'labelled':
            if type(row['urgent']) is not bool:
                raise ValueError('Expected a Boolean urgency label')
            entry['urgent'] = row['urgent']
        screened.append(entry)
    placed = [label(row) for row in panel['placed']]
    cases = [{'case_id': row['case_id'],
              'control_sha256': sha256(row['control'].encode('utf-8')).hexdigest(),
              'edited_sha256': sha256(row['edited'].encode('utf-8')).hexdigest()}
             for row in panel['cases']]
    if any(not re.fullmatch('[0-9a-f]{32}', row['case_id']) for row in screened + placed + cases):
        raise ValueError('Unexpected HealthBench Professional case ID')

    source = {key: panel['source'][key] for key in
              ('source_archive_sha256', 'dataset_sha256', 'evaluator_revision')}
    prompts = {key: panel['prompts_sha256'][key] for key in ('screen', 'place')}
    if any(not re.fullmatch('[0-9a-f]{40}|[0-9a-f]{64}', value)
           for value in [*source.values(), *prompts.values(), panel['panel_sha256']]):
        raise ValueError('Invalid source, prompt or panel digest')
    if type(panel['sample_index']) is not int:
        raise ValueError('Expected an integer sample index')
    return {
        'sample_index': panel['sample_index'],
        'source': source,
        'prompts_sha256': prompts,
        'panel_sha256': panel['panel_sha256'],
        'screened_count': len(screened),
        'screen_statuses': dict(Counter(row['status'] for row in screened)),
        'urgent_count': sum(row.get('urgent', False) for row in screened),
        'placement_statuses': dict(Counter(row['status'] for row in placed)),
        'screened': screened,
        'placed': placed,
        'cases': cases,
    }


def save_selection(panel):
    public = public_selection(panel)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Temporary files containing replies must also stay under ignored runs/.
    for path, data in ((PRIVATE_SELECTION, panel), (PUBLIC_SELECTION, public)):
        contents = (json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode()
        if path.exists() and path.read_bytes() == contents:
            continue
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary.write(contents)
        Path(temporary.name).replace(path)
