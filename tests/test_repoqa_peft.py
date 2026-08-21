from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).parents[1]


def load_script(name: str):
    path = ROOT / "evaluation" / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PREPARE = load_script("prepare_repoqa_tasks.py")
RUN = load_script("run_repoqa_peft.py")


def test_iter_repoqa_tasks_preserves_official_order_and_positions() -> None:
    dataset = {
        "python": [
            {
                "repo": "owner/repo",
                "dependency": {"a.py": ["b.py"], "b.py": []},
                "content": {"a.py": "A", "b.py": "B"},
                "needles": [
                    {"name": "first", "path": "a.py", "description": "one"},
                    {"name": "second", "path": "b.py", "description": "two"},
                ],
            }
        ]
    }
    calls = []

    def fake_topological_sort(_graph):
        return ["b.py", "a.py"]

    def fake_make_context(needle, files, **kwargs):
        calls.append((needle["name"], files, kwargs))
        return {
            "code_context": needle["name"],
            "needle_token_start": 1,
            "needle_token_end": 2,
            "code_context_ntokens": 3,
        }

    rows = list(
        PREPARE.iter_repoqa_tasks(
            dataset,
            languages=["python"],
            code_context_size=8192,
            make_code_context=fake_make_context,
            topological_sort=fake_topological_sort,
            instruction="instruction",
            template="instruction\ncode_context\ndescription\ninstruction",
        )
    )
    assert [row["name"] for row in rows] == ["first", "second"]
    assert [row["position_ratio"] for row in rows] == [0.25, 0.75]
    assert calls[0][1] == [("b.py", "B"), ("a.py", "A")]
    assert calls[0][2]["code_context_size"] == 8192


def test_compose_prompt_uses_official_template_field_order() -> None:
    task = {
        "template": "instruction\ncode_context\ndescription\ninstruction",
        "instruction": "I",
        "code_context": "C",
        "description": "D",
    }
    assert RUN.compose_prompt(task) == "ICDI"


def test_select_tasks_filters_before_limit() -> None:
    tasks = [
        {"language": "python", "repo": "r", "name": "p1"},
        {"language": "java", "repo": "r", "name": "j1"},
        {"language": "python", "repo": "r", "name": "p2"},
    ]
    selected = RUN.select_tasks(tasks, ["python"], 1)
    assert [row["name"] for row in selected] == ["p1"]


def test_task_keys_match_between_preparation_and_generation() -> None:
    task = {"language": "rust", "repo": "o/r", "name": "needle"}
    assert PREPARE.task_key(task) == RUN.task_key(task) == "rust::o/r::needle"


class FakeTensor:
    def __init__(self, ndim: int) -> None:
        self.ndim = ndim
        self.unsqueezed = False

    def unsqueeze(self, dimension: int):
        assert dimension == 0
        self.ndim = 2
        self.unsqueezed = True
        return self


class FakeChatTokenizer:
    def __init__(self, result) -> None:
        self.result = result

    def apply_chat_template(self, messages, **kwargs):
        assert messages == [{"role": "user", "content": "prompt"}]
        assert kwargs == {"return_tensors": "pt", "add_generation_prompt": True}
        return self.result


def test_render_chat_input_ids_accepts_new_batch_encoding_shape() -> None:
    tensor = FakeTensor(ndim=2)
    result = RUN.render_chat_input_ids(
        FakeChatTokenizer({"input_ids": tensor}),
        [{"role": "user", "content": "prompt"}],
    )
    assert result is tensor
    assert not tensor.unsqueezed


def test_render_chat_input_ids_normalizes_legacy_one_dimensional_tensor() -> None:
    tensor = FakeTensor(ndim=1)
    result = RUN.render_chat_input_ids(
        FakeChatTokenizer(tensor),
        [{"role": "user", "content": "prompt"}],
    )
    assert result is tensor
    assert tensor.unsqueezed


def test_stop_token_ids_preserves_official_assistant_suffix() -> None:
    class FakeTokenizer:
        def encode(self, text, *, add_special_tokens):
            assert text == "<|im_end|>\n"
            assert add_special_tokens is False
            return [151645, 198]

    assert RUN.stop_token_ids(FakeTokenizer(), "<|im_end|>\n") == [151645, 198]
