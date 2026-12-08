"""Validate output structure/coverage; reference differences are diagnostic only."""
# 模块说明：分别检查结果格式、全部输入覆盖和参考结果差异；数值差异只记录，不直接判失败。
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent

def canonical(rows):
    return sorted((r['image_id'], r['category_name'], tuple(r['bbox']), r['score']) for r in rows)

# 无框图也必须出现在 run.json 的处理清单中；结果 JSON 本身只包含真实预测框。
def check(rows, run, expected_names, classes):
    errors = []
    processed = run.get('processed', [])
    inputs = run.get('inputs', [])
    names = [r['name'] for r in inputs]
    complete = (len(processed) == len(set(processed)) == len(expected_names)
                and sorted(processed) == sorted(expected_names)
                and len(names) == len(set(names)) == len(expected_names)
                and sorted(names) == sorted(expected_names)
                and run.get('images') == len(expected_names))
    if not complete:
        errors.append('Input/processed image coverage is incomplete or duplicated')
    input_records = {r['name']: r for r in inputs}
    seen = set()
    if not isinstance(rows, list):
        return ['submission.json must be a list'], complete
    for index, r in enumerate(rows):
        try:
            assert isinstance(r, dict) and set(r) == {'image_id', 'category_name', 'bbox', 'score'}
            assert r['image_id'] in processed and r['category_name'] in classes
            assert isinstance(r['bbox'], list) and len(r['bbox']) == 4
            assert all(type(v) in (int, float) and math.isfinite(v) for v in r['bbox'] + [r['score']])
            x, y, x2, y2 = r['bbox']; im = input_records[r['image_id']]
            assert 0 <= x < x2 <= im['width'] and 0 <= y < y2 <= im['height'] and 0 <= r['score'] <= 1
            key = (r['image_id'], r['category_name'], tuple(r['bbox']), r['score'])
            assert key not in seen
            seen.add(key)
        except (AssertionError, KeyError, TypeError, ValueError):
            errors.append(f'Invalid prediction at index {index}')
    return errors, complete

# 忽略记录排列顺序进行内容比较；报告差异图数和框数，不把参考不一致视作格式错误。
def compare(rows, reference):
    actual_by_image = defaultdict(list); reference_by_image = defaultdict(list)
    for r in rows:
        actual_by_image[r['image_id']].append(r)
    for r in reference:
        reference_by_image[r['image_id']].append(r)
    changed = sum(canonical(actual_by_image[n]) != canonical(reference_by_image[n])
                  for n in actual_by_image.keys() | reference_by_image.keys())
    return dict(values_equal_ignoring_order=canonical(rows) == canonical(reference),
                reference_predictions=len(reference), prediction_count_delta=len(rows) - len(reference),
                changed_images=changed, actual_class_counts=dict(Counter(r['category_name'] for r in rows)),
                reference_class_counts=dict(Counter(r['category_name'] for r in reference)),
                decision='diagnostic_only_not_a_reproduction_pass_fail_criterion')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--reference', type=Path,
                   default=(ROOT / json.loads((ROOT / 'configs/assets.json').read_text(encoding='utf-8'))['reference_results']).resolve())
    p.add_argument('--no-reference', action='store_true', help='Check new images without the original 920-image comparison')
    a = p.parse_args()
    rows = json.loads((a.run / 'submission.json').read_text(encoding='utf-8'))
    run = json.loads((a.run / 'run.json').read_text(encoding='utf-8'))
    expected_names = ([r['name'] for r in run['inputs']] if a.no_reference else
                      json.loads((ROOT / 'references/test_inputs.json').read_text(encoding='utf-8'))['filenames'])
    classes = json.loads((ROOT / 'configs/inference.json').read_text(encoding='utf-8'))['classes']
    errors, complete = check(rows, run, expected_names, classes)
    result = dict(status='passed' if not errors else 'failed', scope='format_and_input_coverage_only',
                  all_inputs_processed=complete, predictions=len(rows) if isinstance(rows, list) else None,
                  errors=errors, reproduction_quality='not_determined_without_ground_truth_metrics',
                  note='Reference differences do not cause failure. Compare labeled-set metrics with the same evaluator; no universal numerical tolerance is claimed.')
    if not a.no_reference and not errors:
        with zipfile.ZipFile(a.reference) as z:
            assert z.namelist() == ['submission.json'] and z.testzip() is None
            result['reference_comparison'] = compare(rows, json.loads(z.read('submission.json')))
    (a.run / 'comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))
    if errors:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
