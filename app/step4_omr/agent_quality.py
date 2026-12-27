"""Evidence and arithmetic checks for desktop transcriptions, before and after synthesis."""
from fractions import Fraction
import json
from statistics import median
import re
from xml.etree import ElementTree as ET

from .schema import event_quarters, parse_time_sig


def layout_checks(page):
    systems = page.get('systems') or []
    spaces = [s['sp'] for s in systems if s.get('sp')]
    typical = median(spaces) if spaces else 0
    checks = []
    for s in systems:
        flags = []
        if len(spaces) >= 3 and 0 < (s.get('sp') or 0) < .82 * typical:
            flags.append('small_staff_check_ossia_or_cue')
        if s.get('recovered_barline_xs'):
            flags.append('check_recovered_strokes')
        if s.get('possible_barline_xs'):
            flags.append('check_possible_barlines')
        if s.get('barline_suspect'):
            flags.append('check_spacing')
        if flags:
            checks.append(dict(system_idx=s.get('system_idx'), flags=flags,
                               barline_xs=s.get('barline_xs'), recovered=s.get('recovered_barline_xs', []),
                               candidates=s.get('possible_barline_xs', [])))
    return checks


def same_draft(measures, anchors):
    """A visual recheck hint only. Correct draft notes should remain unchanged."""
    saved, draft = [], []
    for m in measures:
        for v in m.get('voices') or []:
            for e in v.get('events') or []:
                saved.append((e.get('pitch') or '', e.get('type'), e.get('dots') or 0))
        for a in anchors.get(int(m['global_m'])) or []:
            draft.append((a.get('pitch_draft') or '', a.get('type_draft'), a.get('dots') or 0))
    return len(saved) >= 6 and saved == draft


def rhythm(measures, entry=None):
    """Recompute from the actual snapshot. A numerical fallback is never evidence."""
    meter = (entry or {}).get('time_sig')
    result = []
    for m in measures:
        gm = int(m['global_m'])
        meter = m.get('time_sig') or meter
        parsed = parse_time_sig(meter)
        free = bool(m.get('unmeasured') or meter == 'senza-misura')
        expected = None if free or not parsed else parsed[2]
        lengths, sounding = [], False
        for v in m.get('voices', []):
            evs = v.get('events', [])
            sounding |= any(e.get('kind') not in ('rest', 'measure_rest') for e in evs)
            if len(evs) == 1 and evs[0].get('kind') == 'measure_rest':
                continue
            lengths.append(sum((event_quarters(e) for e in evs), Fraction()))
        issue = ''
        if free:
            issue = 'free_meter'
        elif not expected:
            issue = 'unknown_meter'
        elif any(t >= expected * Fraction(7, 4) for t in lengths):
            issue = 'possible_merged_bars'
        elif lengths and all(0 < t < expected for t in lengths) and (gm == 1 or m.get('implicit')):
            issue = 'pickup'
        elif any(t != expected for t in lengths):
            issue = 'duration'
        result.append(dict(m=gm, meter='free' if free else meter, sounding=sounding,
                           expected=str(expected) if expected else None,
                           actual=[str(t) for t in lengths], issue=issue))
    return result


def repair_queue(rows, data, key):
    queue = []
    for r in rows:
        d = data[key(r)]
        try:
            readings = rhythm(d['measures'], d.get('entry_state'))
        except (ValueError, TypeError, ZeroDivisionError, KeyError):
            queue.append((r, 'invalid_rhythm', []))
            continue
        bad = [x for x in readings if x['issue'] in ('duration','possible_merged_bars','unknown_meter')]
        if any(x['issue'] == 'unknown_meter' and (x['sounding'] or x['actual']) for x in bad):
            queue.append((r, 'unknown_meter', bad))
        elif len(bad) >= 3 and len(bad)*2 >= len(readings):
            queue.append((r, 'check_meter_change_or_bar_grid', bad))
        elif any(x['issue'] == 'possible_merged_bars' for x in bad):
            queue.append((r, 'possible_merged_bars', bad))
    return queue


def validate_review(items, observations, data, key, marks):
    """Bind the actual bar and visible mark inventory to each reviewed window."""
    if not isinstance(observations, dict):
        return 'Expected a JSON object keyed by review window number.'
    for i, r in enumerate(items, 1):
        doc = data[key(r)]
        bars = rhythm(doc['measures'], doc.get('entry_state'))
        row = observations.get(str(i))
        sounding = [b for b in bars if b['sounding']]
        if not sounding and row is None:
            continue
        if not isinstance(row, dict):
            return f'Window {i}: supply a visual observation.'
        gm = row.get('m')
        ref = next((b for b in (sounding or bars) if b['m'] == gm), None)
        if not ref or row.get('meter') != ref['meter']:
            return f'Window {i}: check the sounding bar number and meter against the page. Fix the save first.'
        note = str(row.get('detail') or '').strip()
        if len(note) < 8 or not re.search(r'\d', note):
            return f'Window {i}: describe a concrete beat, pitch, symbol or rest location with a number.'
        seen = row.get('marks')
        actual = {typ for _, typ, _ in marks(doc['measures'])}
        if not isinstance(seen, list) or not all(isinstance(x,str) for x in seen) or set(seen) != actual:
            return f'Window {i}: printed categories differ from saved marks. Check the original, correct omissions and refresh.'
        if not actual and row.get('verified_absent') is not True:
            return f'Window {i}: check above and below the staff. Only confirm verified absence.'
        if any(b['issue'] == 'free_meter' for b in bars) and not row.get('free_reason'):
            return f'Window {i}: give visual evidence in free_reason for the unmeasured passage.'
        changes = [a['fifths'] for m in doc['measures'] for a in m.get('attributes_changes', [])
                   if isinstance(a,dict) and a.get('fifths') is not None]
        if row.get('key_changes', []) != changes:
            return f'Window {i}: compare changes to the printed key signature and save attributes_changes with fifths.'
    return ''


def final_checks(score, audit, units, path, integrity, verification):
    """Separate reviewed drafts from results eligible for automatic delivery."""
    issues, blockers = [], []
    total = int(score.get('measures_total') or 0)
    exact = int(score.get('measures_beat_exact') or 0)
    if not total or not 0 <= exact <= total:
        blockers.append('invalid_final_counts')
    if score.get('status') != 'OK' or exact < total:
        issues.append('final_xml_warnings')
    if score.get('dtd_order_violations') or any(v for k,v in integrity.items()
            if k.startswith(('unclosed_', 'extra_', 'orphan_'))):
        blockers.append('xml_integrity')
    if audit.get('absent_in_export'):
        blockers.append('lost_mark_category')
    if verification.get('after_ghost_exact', 0) < verification.get('measures_total', 0):
        issues.append('source_rhythm_not_fully_verified')
    if total and (total-exact >= 3 and exact / total < .90):
        blockers.append('widespread_beat_errors')
    root = ET.parse(path).getroot()
    actual_slots = sum(len(part.findall('measure')) for part in root.findall('part'))
    if actual_slots != total:
        blockers.append('xml_measure_count_mismatch')
    musical = sum(1 for n in root.iter('note') if n.find('rest') is None)
    if musical >= 16 and not any(audit.get('source_counts', {}).values()):
        issues.append('no_expression_marks_verify_original')
    source_meters, source_keys = set(), set()
    for u in units:
        for m in u['measures']:
            ts = parse_time_sig(m.get('time_sig'))
            if ts and not m.get('unmeasured'):
                source_meters.add(ts[:2])
            for ac in m.get('attributes_changes') or []:
                if isinstance(ac, dict) and ac.get('fifths') is not None:
                    source_keys.add(str(ac['fifths']))
    xml_meters = set()
    for time in root.iter('time'):
        pairs = list(zip(time.findall('beats'),time.findall('beat-type')))
        ts = parse_time_sig('+'.join(f'{b.text}/{t.text}' for b,t in pairs))
        if ts:
            xml_meters.add(ts[:2])
    if len(source_meters)>1 and len(xml_meters)<len(source_meters):
        blockers.append('meter_changes_disappeared')
    if len(source_keys)>1 and len({k.text for k in root.iter('fifths')})<len(source_keys):
        blockers.append('key_changes_disappeared')
    return dict(blockers=blockers, warnings=issues, final_exact=exact, final_total=total,
                residual=(score.get('residual_beat_errors') or [])[:12],
                action='Review the flagged original bars and window JSON, save corrections, refresh marks-review and recompile.' if issues or blockers else '')


def diagnostics(rd, status):
    """Opt-in local archive. Never collect configuration, secrets, source scans or unrelated jobs."""
    import platform
    import uuid
    import zipfile
    path = rd / ("NoteLens-diagnostic-" + uuid.uuid4().hex[:10] + ".zip")
    patterns = ("step3_page_layout.json", "step4_omr/agent_tasks/manifest.json",
                "step4_omr/agent_tasks/marks_review/p*.json", "step4_omr/agent_windows/*.json",
                "step4_omr/step4c_verified.json", "step4_omr/step4_metrics.json",
                "step5_omr/step5_report.json", "step5_omr/*.musicxml")
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("diagnostic.json", json.dumps(dict(format="agent-review-2", status=status,
                         python=platform.python_version(), system=platform.system()), ensure_ascii=False))
        for glob in patterns:
            for src in sorted(rd.glob(glob)):
                if src.is_file() and src.resolve().is_relative_to(rd.resolve()) and not src.is_symlink():
                    archive.write(src,src.relative_to(rd).as_posix())
    return dict(ok=True,path=str(path),contains_score_and_paths=True,uploaded=False)
