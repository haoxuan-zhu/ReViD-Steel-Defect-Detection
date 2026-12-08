"""Original selected-class postprocessing with portable dependency bindings."""
# 模块说明：最终逐类视图筛选、WBF、支持评分和阈值过滤；参数来自 configs/inference.json。
from types import SimpleNamespace
from ensemble_boxes_wbf import weighted_boxes_fusion
from fusion import fused
from flip_agreement import adjust

D = SimpleNamespace(B=SimpleNamespace(
    fused=fused, weighted_boxes_fusion=weighted_boxes_fusion, adjust=adjust,
    GRID=[0.6, 0.45, 0.75, 0.3, 0.9], SUPPORT=[0.25, 0.5, 1.0]))
KEY = lambda r: (r['image_id'], r['category_id'], -r['score'], *r['bbox'])


# 各类别先选视图，再独立融合和评分，最后按自身阈值过滤；输入顺序参与 WBF，须保持。
def selected_rows(raw, image, size, policies, overlaps, selected):
    result = []
    for ci, op in enumerate(selected['indices'], 1):
        assert 0 <= op < 15
        policy = policies[ci-1]
        rows = [r for r in raw if r['category_id'] == ci and
                (policy == 0 or (not r['view_id'].startswith('gamma') if policy == 1
                                 else not r['view_id'].startswith('tile')))]
        # WBF partitions by label internally. Preserve each label's input order.
        base = D.B.fused(rows, {image: size}, D.B.GRID[op % 5], D.B.weighted_boxes_fusion)
        adjusted = D.B.adjust(rows, base, floor=D.B.SUPPORT[op // 5], overlap=overlaps[ci-1])
        result.extend(r for r in adjusted if r['score'] >= selected['thresholds'][ci-1])
    return sorted(result, key=KEY)
