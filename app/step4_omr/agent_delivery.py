"""Checks for desktop-Agent runs only. Never use local OMR to fill missing Agent work."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

from .schema import atomic_write_json


def _load(path):
    try:
        obj = json.loads(path.read_bytes())
        return obj if isinstance(obj, dict) else {}
    except (ValueError, OSError):
        return {}


def _key(row):
    return row['unit_key'] + '::' + row['window_file']


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def _location(rd, row):
    info = {k: row[k] for k in ('page_no','unit_key','window_file','measures','track_ids',
            'macro_views','view_image_path','prompt_path','zoom_clean_path','anchored_path') if row.get(k) is not None}
    for k, sub in (('prompt_path','agent_tasks'), ('zoom_clean_path','zoom_clean'), ('anchored_path','anchored')):
        if info.get(k):
            p = rd / 'step4_omr' / sub / Path(info[k].replace(chr(92), '/')).name
            if p.is_file():
                info[k] = str(p)
    return info


def _issue(rd, row, doc):
    if not doc or doc.get('run_dir_name') not in ('', None, rd.name):
        return 'missing_or_foreign'
    if doc.get('unit_key') != row['unit_key'] or doc.get('window_file') != row['window_file']:
        return 'wrong_window'
    try:
        ms = doc['measures']
        got = [int(m['global_m']) for m in ms]
        if (not got or sorted(got) != sorted(map(int, row['measures'])) or
                (doc.get('save_issue_summary') or {}).get('missing_measures')):
            return 'measure_mismatch'
        if any(m.get('vlm_notes') == 'MISSING_FROM_VLM_FALLBACK_REST' or
               not any(isinstance(v.get('events'),list) and any(isinstance(e,dict) and e.get('kind')
                       for e in v['events']) for v in m.get('voices', [])) for m in ms):
            return 'empty_or_placeholder'
        if doc.get('save_needs_fix') and int(doc.get('save_attempt', 1)) < 2:
            return 'retry'
    except (TypeError, KeyError, AttributeError, ValueError):
        return 'invalid_measures'
    return ''


def _marks(ms):
    result = []
    def visit(obj, gm):
        if isinstance(obj, list):
            for child in obj:
                visit(child, gm)
        if not isinstance(obj, dict):
            return
        typ = obj.get('type')
        if typ in ('words','dynamics','rehearsal','metronome','wedge','octave_shift','pedal'):
            result.append([gm, typ, obj.get('text') or obj.get('value') or obj.get('wedge_type')
                           or obj.get('per_minute') or obj.get('shift_type') or ''])
        for k, v in obj.items():
            if k in ('articulations','technical','ornaments','fermata','slurs','lyrics') and v:
                result.append([gm, k, v])
            elif isinstance(v, (list, dict)):
                visit(v, gm)
    for m in ms:
        visit(m, m.get('global_m'))
    return result


def _failed(reason, **kw):
    return dict(ok=False, ready_to_compile=False, message=reason, **kw)


def inspect_run(rd, filename, *, snapshot=None, jobs=None, show_review=False,
                confirm=None, token='', evidence=''):
    """Audit exact current files or the exact snapshot that compile will stitch."""
    tasks = rd / 'step4_omr' / 'agent_tasks'
    manifest = _load(tasks / 'manifest.json')
    rows = manifest.get('windows')
    skipped = set(manifest.get('skipped_units', []))
    if (not isinstance(rows, list) or (not rows and not skipped)
            or manifest.get('total', len(rows)) != len(rows)
            or manifest.get('run_id') not in (None, '', rd.name)):
        return _failed('Missing, foreign or inconsistent manifest. Check the run directory.',
                       blocked_by_manifest=True)
    if any(not isinstance(r, dict) or not all(r.get(k) for k in
           ('page_no','unit_key','window_file','measures')) for r in rows):
        return _failed('Invalid window in manifest', blocked_by_manifest=True)
    keys = {_key(r) for r in rows}
    if len(keys) != len(rows):
        return _failed('Duplicate window identifiers', blocked_by_manifest=True)
    if jobs is not None:
        actual = {j.unit_key for j in jobs}
        expected = {r['unit_key'] for r in rows} | skipped
        if actual != expected:
            return _failed('Use exactly the prepared score and page selection.',
                           blocked_by_page_scope=True, pages_filter=manifest.get('pages_filter',''),
                           mismatched_units=sorted(actual ^ expected)[:8])
    pages = {}
    data = {}
    missing, retry, warnings = [], [], []
    for r in rows:
        key = _key(r)
        d = (snapshot.get(key) if snapshot is not None else
             _load(rd / 'step4_omr' / 'agent_windows' / filename(r['unit_key'], r['window_file'])))
        issue = _issue(rd, r, d)
        if issue:
            (retry if issue == 'retry' else missing).append((r, issue))
            if issue != 'retry':
                continue
        if d.get('save_needs_fix'):
            warnings.append(r)
        pages.setdefault(int(r['page_no']), []).append(r)
        data[key] = d
    out = dict(ok=True, run_id=rd.name, profile=manifest.get('profile','standard'),
               pages_filter=manifest.get('pages_filter',''), manifest_path=str(tasks/'manifest.json'),
               total_windows=len(rows), done_windows=len(rows)-len(missing), pending_windows=len(missing),
               windows_needing_fix_count=len(warnings), windows_requiring_retry_count=len(retry),
               ready_to_compile=False, review_pages_pending=None)
    for name, queue in [('first_pending',missing),('first_required_retry',retry)]:
        if queue:
            r, issue = queue[0]
            out[name] = dict(_location(rd, r), reason=issue)
    if missing or retry:
        out['next_action'] = 'recheck_first_required_retry' if retry else 'transcribe_first_pending'
        if snapshot is not None or confirm is not None:
            out.update(ok=False, blocked_by_incomplete_windows=True,
                       message='No export. Review or transcribe the indicated window, save, then resume.')
        return out

    receipts = tasks / 'marks_review'
    pending = []
    for page, items in sorted(pages.items()):
        path = receipts / ('p%03d.json' % page)
        stamp = _digest([rd.name, manifest.get('profile'), page,
                         [(r['measures'],data[_key(r)]) for r in items]])
        if confirm == page:
            note = evidence.strip()
            if token != stamp or len(note) < 8:
                return _failed('Review this page again. Use the latest review_token and descriptive visual evidence.',
                               blocked_by_stale_review=True)
            receipts.mkdir(parents=True, exist_ok=True)
            atomic_write_json(path, dict(page=page, review_token=stamp, evidence=note))
        receipt = _load(path)
        if receipt.get('review_token') == stamp and receipt.get('evidence'):
            continue
        pending.append(page)
        if show_review and len(pending)==1:
            raw = rd / 'pages_raw' / ('page_%03d.png' % page)
            checks = []
            for r in items:
                d = data[_key(r)]
                marks = _marks(d['measures'])
                checks.append(dict(_location(rd,r), saved_marks=marks, save_attempt=d.get('save_attempt'),
                    issues=d.get('save_issue_summary',{}), alerts=d.get('mark_omission_alerts',[]),
                    all_rest=all(e.get('kind') in ('rest','measure_rest')
                                 for m in d['measures'] for v in m['voices'] for e in v.get('events',[]))))
            out['review'] = dict(page=page, review_token=stamp, raw_page=str(raw) if raw.is_file() else None,
               windows=checks, instructions='Compare original image to saved marks: all text, tempo, articulation, '
               'technical signs, dynamics, cresc./dim. direction, slurs and rests. Correct with save first. '
               'Refresh token after changes. Confirm only verified pages with evidence.')
    if confirm is not None and confirm not in pages:
        return _failed('Page not present in current review.')
    out.update(review_pages_pending=pending, ready_to_compile=not pending,
               next_action='marks-review' if pending else 'finish_final_checks_then_compile')
    if pending and snapshot is not None:
        out.update(ok=False, blocked_by_marks_review=True,
                   message='Run marks-review. Verify markings on each remaining page before export.')
    return out


def verify_layout(run_dir, jobs, layout, saved, classify):
    """Compare the exact source plan to the saved window set before doing any synthesis."""
    missing = []
    required = set()
    for job in jobs:
        unit = layout.get(job.unit_key)
        if not unit:
            return _failed('Missing Step 4a unit', blocked_by_missing_unit=True, unit_key=job.unit_key)
        if classify(job, unit)[0] == 'skip':
            continue
        windows = unit.get('reading_windows') or []
        if not windows:
            return _failed('No source windows in non-rest unit', blocked_by_missing_unit=True, unit_key=job.unit_key)
        for wm in windows:
            key = job.unit_key + '::' + wm['window_file']
            required.add(key)
            got = saved.get(key)
            if not got:
                missing.append(key)
                continue
            expected = sorted(int(x['global_m']) for x in wm.get('measures_in_window', []))
            if expected and sorted(int(x['global_m']) for x in got['measures']) != expected:
                missing.append(key)
    if missing or set(saved) != required:
        return _failed('Review the window plan and coverage before export.', blocked_by_incomplete_windows=True,
                       mismatched_windows=(missing + sorted(set(saved)-required))[:10])
    return None


def audit_export(units, path):
    """Counts are evidence of omissions, not an accuracy metric."""
    counts = Counter()
    for u in units:
        for _, typ, value in _marks(u['measures']):
            counts[typ] += 1
    root = ET.parse(path).getroot()
    tags = Counter(n.tag.rsplit('}',1)[-1] for n in root.iter())
    mapping = dict(words='words', articulations='articulations', technical='technical', dynamics='dynamics',
                   wedge='wedge', slurs='slur', rehearsal='rehearsal', metronome='metronome',
                   ornaments='ornaments', fermata='fermata', lyrics='lyric')
    return dict(source_counts=dict(counts), xml_counts={k:tags[v] for k,v in mapping.items()},
                absent_in_export=[k for k,v in mapping.items() if counts[k] and not tags[v]])
