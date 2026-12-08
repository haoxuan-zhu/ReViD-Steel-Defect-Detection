"""Shared exact-event validation search primitives."""


def rows_key(row):
    return row['image_id'], row['category_id'], -row['score'], *row['bbox']


def keep_view(view, policy):
    if policy == 0:
        return True
    if policy == 1:
        return not view.startswith('gamma')
    if policy == 2:
        return not view.startswith('tile')
    raise ValueError(policy)


def fuse_options(raw, image, size, category, options):
    """Reuse only identical intermediate computations; preserve input order."""
    from ensemble_boxes_wbf import weighted_boxes_fusion
    from fusion import fused
    from flip_agreement import adjust
    filtered, merged, adjusted, result = {}, {}, {}, {}
    for option in options:
        policy = option['policy']
        if policy not in filtered:
            filtered[policy] = [r for r in raw if r['category_id'] == category
                                and keep_view(r['view_id'], policy)]
        rows = filtered[policy]
        merge_key = policy, option['iou']
        if merge_key not in merged:
            merged[merge_key] = fused(rows, {image: size}, option['iou'], weighted_boxes_fusion)
        # floor=1 is exactly the original identity branch, independent of overlap.
        adjustment_key = (*merge_key, option['floor'],
                          None if option['floor'] == 1 else option['overlap'])
        if adjustment_key not in adjusted:
            adjusted[adjustment_key] = adjust(rows, merged[merge_key],
                                              floor=option['floor'], overlap=option['overlap'])
        result[option['id']] = adjusted[adjustment_key]
    return result


def select(curves, initial, gt_count, class_count, option_count, max_sweeps):
    """Original exact-event coordinate selection, generalized to declared classes."""
    import numpy as np
    from tta_selection import point, scalar, best_index
    assert len(curves) == option_count * class_count
    def value(op, ci, threshold):
        th, values = curves[op, ci]
        ix = int(np.searchsorted(-th, -threshold, side='right') - 1)
        return values[ix] if ix >= 0 else np.zeros(3)
    def evaluate(indices, thresholds):
        total = sum((value(indices[ci], ci, thresholds[ci]) for ci in range(class_count)),
                    np.zeros(3))
        return dict(indices=list(indices), thresholds=list(thresholds),
                    point=scalar(point(total[None, :], gt_count), 0))
    seeds = [evaluate(initial['indices'], initial['thresholds']),
             evaluate([0] * class_count, [0.001] * class_count)]
    baseline = initial['indices']
    def rank(candidate):
        m = candidate['point']
        return tuple(m[k] for k in ('score', 'ap50', 'recall', 'precision')) + (
            -sum(a != b for a, b in zip(candidate['indices'], baseline)),
            sum(candidate['thresholds']), tuple(-i for i in candidate['indices']),
            tuple(candidate['thresholds']))
    winners, trace = list(seeds), []
    for si, seed in enumerate(seeds):
        for order in (list(range(class_count)), list(reversed(range(class_count)))):
            current = seed
            for sweep in range(max_sweeps):
                before = current['indices'], current['thresholds']
                for ci in order:
                    total = sum((value(current['indices'][cj], cj, current['thresholds'][cj])
                                 for cj in range(class_count) if cj != ci), np.zeros(3))
                    candidates = [current]
                    for op in range(option_count):
                        th, values = curves[op, ci]
                        th, values = np.r_[1.00000001, th], np.vstack((np.zeros(3), values))
                        m = point(total + values, gt_count)
                        ix = best_index(m)
                        ii, tt = current['indices'].copy(), current['thresholds'].copy()
                        ii[ci], tt[ci] = op, float(th[ix])
                        candidates.append(dict(indices=ii, thresholds=tt, point=scalar(m, ix)))
                    current = max(candidates, key=rank)
                trace.append(dict(seed=si, order=order, sweep=sweep + 1, selected=current))
                if (current['indices'], current['thresholds']) == before:
                    break
            winners.append(current)
    chosen = max(winners, key=rank)
    assert chosen['point']['score'] >= max(s['point']['score'] for s in seeds)
    return dict(selected=chosen, seeds=seeds, trace=trace,
                algorithm='original exact-event coordinate selection; finite declared search, not a global optimality proof')
