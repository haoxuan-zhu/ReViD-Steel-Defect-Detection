"""Reuse identical resize/normalization within consecutive I/H/V groups."""
from collections import deque
from itertools import groupby
from fast_engine import FastEngine


class FlipReuseEngine(FastEngine):
    def prepare_group(self, group):
        assert [s['flip'] for s in group] in (['I'], ['I', 'H', 'V'])
        first = group[0]
        assert all(s['image'] is first['image'] for s in group)
        metadata, tensor, size = super().prepare(first)
        result = [(metadata, tensor, size)]
        for spec in group[1:]:
            metadata = {k: v for k, v in spec.items() if k != 'image'}
            result.append((metadata, tensor.flip(-1 if spec['flip'] == 'H' else -2), size))
        return result

    def prepared(self, specs):
        def key(spec):
            return spec['name'], spec['view_id'].rsplit('/', 1)[0], spec['x'], spec['y']
        groups = (list(group) for _, group in groupby(specs, key))
        pending = deque()
        for _ in range(2 * self.workers):
            try:
                group = next(groups)
            except StopIteration:
                break
            pending.append(self.pool.submit(self.prepare_group, group))
        while pending:
            prepared = pending.popleft().result()
            try:
                group = next(groups)
            except StopIteration:
                pass
            else:
                pending.append(self.pool.submit(self.prepare_group, group))
            yield from prepared
