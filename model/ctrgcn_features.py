"""Feature-map access for the upstream CTR-GCN network.

The CTR-GCN network (``model/ctrgcn.py``) and the NTU skeleton graph (``graph/``) are
third-party code from SkeletonGCL (https://github.com/OliverHxh/SkeletonGCL, based on
CTR-GCN, https://github.com/Uason-Chen/CTR-GCN) and are not redistributed in this
repository. Clone SkeletonGCL to ``external/SkeletonGCL`` (or set ``SKELETONGCL_ROOT``);
this module loads its ``model/ctrgcn.py`` and adds the feature-map methods that the
pairwise scorer needs:

* ``forward_feature_map(x)`` -> (feature map (N*M, C, T, V), graph, N, M)
* ``extract_feature(x)``     -> pooled 256-D feature per sample
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

from project_paths import REPO_ROOT

_UPSTREAM: ModuleType | None = None


def upstream_root() -> Path:
    return Path(os.environ.get("SKELETONGCL_ROOT", REPO_ROOT / "external" / "SkeletonGCL")).resolve()


def _load_upstream() -> ModuleType:
    global _UPSTREAM
    if _UPSTREAM is None:
        root = upstream_root()
        path = root / "model" / "ctrgcn.py"
        if not path.is_file():
            raise FileNotFoundError(
                f"Upstream CTR-GCN not found at {path}. Clone https://github.com/OliverHxh/SkeletonGCL "
                "to external/SkeletonGCL or set SKELETONGCL_ROOT (see README)."
            )
        if str(root) not in sys.path:
            sys.path.append(str(root))  # upstream `graph` package for "graph.ntu_rgb_d.Graph"
        spec = importlib.util.spec_from_file_location("skeletongcl_ctrgcn", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _UPSTREAM = module
    return _UPSTREAM


def build_feature_ctrgcn(**kwargs):
    """Upstream CTR-GCN ``Model`` with feature-map access; same parameters and weights."""

    upstream = _load_upstream()

    class FeatureCTRGCN(upstream.Model):
        def forward_feature_map(self, x):
            if len(x.shape) == 3:
                n, t, _vc = x.shape
                x = x.view(n, t, self.num_point, -1).permute(0, 3, 1, 2).contiguous().unsqueeze(-1)
            n, c, t, v, m = x.size()
            x = x.permute(0, 4, 3, 1, 2).contiguous().view(n, m * v * c, t)
            x = self.data_bn(x)
            x = x.view(n, m, v, c, t).permute(0, 1, 3, 4, 2).contiguous().view(n * m, c, t, v)
            for layer in (self.l1, self.l2, self.l3, self.l4, self.l5, self.l6, self.l7, self.l8, self.l9):
                x, _ = layer(x)
            x, graph = self.l10(x)
            graph = graph.view(n, m, -1, x.size(1), v, v)
            return x, graph, n, m

        def extract_feature(self, x):
            feature_map, _graph, batch_size, num_person = self.forward_feature_map(x)
            pooled = feature_map.view(batch_size, num_person, feature_map.size(1), -1).mean(3).mean(1)
            return self.drop_out(pooled)

    return FeatureCTRGCN(**kwargs)


__all__ = ["build_feature_ctrgcn", "upstream_root"]
