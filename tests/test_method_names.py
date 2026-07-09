from pathlib import Path

import yaml

from dapacking.packing.packers import available_packing_methods


def test_experiment_matrix_uses_explicit_packing_method_names() -> None:
    matrix = yaml.safe_load(Path("packing_strategies/configs/experiment_matrix.yaml").read_text(encoding="utf-8"))
    in_process_methods = set(available_packing_methods())
    external_methods = set(matrix.get("external_baselines", {}))

    for method in matrix["packing_methods"]:
        assert method in in_process_methods or method in external_methods

    old_fragments = [
        "_v2_",
        "_strong_edges_only",
        "_high_precision_only",
        "_high_precision_random_order",
        "_high_precision_reverse_order",
    ]
    for method in matrix["packing_methods"]:
        assert not any(fragment in method for fragment in old_fragments)
