from __future__ import annotations

import math
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from posttrain_lab.benchmark import (
    BenchmarkError,
    BenchmarkPlan,
    BenchmarkProvenance,
    BenchmarkVariant,
    TrainOutcome,
    build_subset,
    build_variant_result,
    correctness_gate,
    holdout_leakage,
    measure_variant,
    perplexity,
    run_benchmark,
    throughput_samples_per_second,
    trl_train_and_eval,
)
from posttrain_lab.dataset import split_records
from posttrain_lab.environment import EnvironmentInfo

# --------------------------------------------------------------------------------------
# Fixtures / factories
# --------------------------------------------------------------------------------------


def _env(*, cuda: bool = True, gpu: str | None = "Tesla T4") -> EnvironmentInfo:
    return EnvironmentInfo(
        python_version="3.11.0",
        python_implementation="CPython",
        platform="Linux",
        packages={"torch": "2.5.0"},
        cuda_available=cuda,
        cuda_runtime_version="12.4" if cuda else None,
        gpu_name=gpu,
        gpu_total_memory_bytes=16 * 1024**3 if cuda else None,
        gpu_capability="7.5" if cuda else None,
        device_count=1 if cuda else 0,
    )


def _corpus(n: int = 10) -> list[dict[str, Any]]:
    return [{"prompt": f"question {i}?", "response": f"answer {i}"} for i in range(n)]


def _outcome(**overrides: Any) -> TrainOutcome:
    base = dict(
        train_loss=1.2,
        base_eval_loss=2.0,
        tuned_eval_loss=1.5,
        wall_time_s=10.0,
        train_samples=6,
        eval_sample_count=2,
        peak_allocated_bytes=1_000,
        peak_reserved_bytes=2_000,
        timing_synchronized=True,
    )
    base.update(overrides)
    return TrainOutcome(**base)  # type: ignore[arg-type]


BASELINE = BenchmarkVariant("baseline", 2, 8, gradient_checkpointing=False)
CHECKPOINT = BenchmarkVariant("grad-ckpt", 2, 8, gradient_checkpointing=True)


def _provenance(**overrides: str) -> BenchmarkProvenance:
    values = {
        "model_revision": "a" * 40,
        "dataset_name": "databricks/databricks-dolly-15k",
        "dataset_config": "closed_qa",
        "dataset_revision": "b" * 40,
        "dataset_license": "CC BY-SA 3.0",
        "dataset_source": "https://huggingface.co/datasets/databricks/databricks-dolly-15k",
    }
    values.update(overrides)
    return BenchmarkProvenance(**values)


# --------------------------------------------------------------------------------------
# BenchmarkVariant / BenchmarkPlan validation
# --------------------------------------------------------------------------------------


def test_variant_effective_batch_size_and_dict() -> None:
    assert BASELINE.effective_batch_size == 16
    payload = BASELINE.to_dict()
    assert payload["effective_batch_size"] == 16
    assert payload["gradient_checkpointing"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "  "},
        {"per_device_train_batch_size": 0},
        {"gradient_accumulation_steps": -1},
    ],
)
def test_variant_rejects_invalid(kwargs: dict[str, Any]) -> None:
    args = {"name": "v", "per_device_train_batch_size": 2, "gradient_accumulation_steps": 8,
            "gradient_checkpointing": False}
    args.update(kwargs)
    with pytest.raises(BenchmarkError):
        BenchmarkVariant(**args)  # type: ignore[arg-type]


def test_plan_happy_path_exposes_effective_batch() -> None:
    plan = BenchmarkPlan(
        model_name="m",
        variants=(BASELINE, CHECKPOINT),
        subset_size=8,
        provenance=_provenance(),
    )
    assert plan.effective_batch_size == 16
    assert plan.to_dict()["variants"][0]["name"] == "baseline"
    assert plan.to_dict()["provenance"]["model_revision"] == "a" * 40


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_revision", "main"),
        ("dataset_revision", "latest"),
        ("dataset_name", " "),
        ("dataset_license", ""),
        ("dataset_source", " "),
    ],
)
def test_provenance_rejects_mutable_or_empty_fields(field: str, value: str) -> None:
    with pytest.raises(BenchmarkError):
        _provenance(**{field: value})


def test_plan_rejects_mismatched_effective_batch() -> None:
    other = BenchmarkVariant("wide", 4, 8, gradient_checkpointing=False)  # eff 32
    with pytest.raises(BenchmarkError, match="effective batch size"):
        BenchmarkPlan(model_name="m", variants=(BASELINE, other), subset_size=8)


def test_plan_rejects_too_many_variants() -> None:
    variants = tuple(
        BenchmarkVariant(f"v{i}", 2, 8, gradient_checkpointing=bool(i % 2)) for i in range(4)
    )
    with pytest.raises(BenchmarkError, match="at most"):
        BenchmarkPlan(model_name="m", variants=variants, subset_size=8)


def test_plan_rejects_duplicate_names() -> None:
    twin = BenchmarkVariant("baseline", 2, 8, gradient_checkpointing=True)
    with pytest.raises(BenchmarkError, match="unique"):
        BenchmarkPlan(model_name="m", variants=(BASELINE, twin), subset_size=8)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"variants": ()},
        {"model_name": " "},
        {"subset_size": 0},
        {"train_ratio": 1.5},
        {"num_train_epochs": 0},
    ],
)
def test_plan_rejects_invalid(kwargs: dict[str, Any]) -> None:
    args: dict[str, Any] = {
        "model_name": "m",
        "variants": (BASELINE,),
        "subset_size": 8,
    }
    args.update(kwargs)
    with pytest.raises(BenchmarkError):
        BenchmarkPlan(**args)


# --------------------------------------------------------------------------------------
# Pure math
# --------------------------------------------------------------------------------------


def test_throughput_guards_zero_seconds() -> None:
    assert throughput_samples_per_second(10, 0) == 0.0
    assert throughput_samples_per_second(10, 2) == 5.0


def test_perplexity_finite_and_nonfinite() -> None:
    assert perplexity(0.0) == pytest.approx(1.0)
    assert perplexity(math.nan) == math.inf
    assert perplexity(math.inf) == math.inf
    assert perplexity(1e9) == math.inf  # overflow guard


def test_build_subset_is_order_independent_and_bounded() -> None:
    corpus = _corpus(10)
    forward = build_subset(corpus, size=5, seed=42)
    reversed_subset = build_subset(list(reversed(corpus)), size=5, seed=42)
    assert forward == reversed_subset
    assert len(forward) == 5
    # size larger than corpus returns the whole corpus
    assert len(build_subset(corpus, size=99, seed=42)) == 10


def test_build_subset_validates_inputs() -> None:
    with pytest.raises(BenchmarkError):
        build_subset(_corpus(3), size=0, seed=1)
    with pytest.raises(BenchmarkError):
        build_subset([], size=3, seed=1)


def test_holdout_leakage_counts_shared_prompts() -> None:
    train = [{"prompt": "a"}, {"prompt": "b"}]
    evaluation = [{"prompt": "b"}, {"prompt": "c"}]
    assert holdout_leakage(train, evaluation) == 1
    assert holdout_leakage(train, [{"prompt": "z"}]) == 0


def test_build_variant_result_derives_fields() -> None:
    result = build_variant_result(BASELINE, _outcome())
    assert result.throughput_samples_per_s == pytest.approx(0.6)  # 6 / 10s
    assert result.eval_loss_delta == pytest.approx(-0.5)  # 1.5 - 2.0
    assert result.tuned_perplexity == pytest.approx(math.exp(1.5))
    assert result.base_perplexity == pytest.approx(math.exp(2.0))


# --------------------------------------------------------------------------------------
# Correctness gate
# --------------------------------------------------------------------------------------


def _results() -> list:
    return [
        build_variant_result(BASELINE, _outcome()),
        build_variant_result(CHECKPOINT, _outcome()),
    ]


def test_gate_passes_when_all_conditions_met() -> None:
    checks = correctness_gate(_env(), _results(), holdout_leakage_count=0)
    assert all(check.passed for check in checks)
    names = {check.name for check in checks}
    assert "variant_equivalence" in names


def test_gate_flags_missing_hardware() -> None:
    checks = correctness_gate(_env(cuda=False, gpu=None), _results(), holdout_leakage_count=0)
    assert any(c.name == "hardware_recorded" and not c.passed for c in checks)


def test_gate_flags_leakage() -> None:
    checks = correctness_gate(_env(), _results(), holdout_leakage_count=3)
    assert any(c.name == "no_holdout_leakage" and not c.passed for c in checks)


def test_gate_flags_nonfinite_loss() -> None:
    bad = [build_variant_result(BASELINE, _outcome(train_loss=math.nan))]
    checks = correctness_gate(_env(), bad, holdout_leakage_count=0)
    assert any(c.name == "losses_finite" and not c.passed for c in checks)


def test_gate_flags_empty_evaluation() -> None:
    empty = [build_variant_result(BASELINE, _outcome(eval_sample_count=0))]
    checks = correctness_gate(_env(), empty, holdout_leakage_count=0)
    assert any(c.name == "evaluation_nonempty" and not c.passed for c in checks)


def test_gate_flags_variant_divergence() -> None:
    diverged = [
        build_variant_result(BASELINE, _outcome(tuned_eval_loss=1.5)),
        build_variant_result(CHECKPOINT, _outcome(tuned_eval_loss=2.9)),
    ]
    checks = correctness_gate(_env(), diverged, holdout_leakage_count=0)
    assert any(c.name == "variant_equivalence" and not c.passed for c in checks)


def test_gate_skips_equivalence_for_single_variant() -> None:
    single = [build_variant_result(BASELINE, _outcome())]
    checks = correctness_gate(_env(), single, holdout_leakage_count=0)
    assert not any(c.name == "variant_equivalence" for c in checks)


def test_gate_empty_results_fail() -> None:
    checks = correctness_gate(_env(), [], holdout_leakage_count=0)
    assert any(c.name == "results_present" and not c.passed for c in checks)


# --------------------------------------------------------------------------------------
# Orchestration with an injected trainer
# --------------------------------------------------------------------------------------


def test_measure_variant_uses_injected_trainer() -> None:
    split = split_records(_corpus(8), train_ratio=0.75, seed=42)
    plan = BenchmarkPlan(model_name="m", variants=(BASELINE,), subset_size=8)
    seen: list[str] = []

    def fake(variant, _plan, train, evaluation):  # type: ignore[no-untyped-def]
        seen.append(variant.name)
        return _outcome(train_samples=len(train), eval_sample_count=len(evaluation))

    result = measure_variant(BASELINE, plan, split, train_and_eval=fake)
    assert seen == ["baseline"]
    assert result.name == "baseline"


def test_run_benchmark_end_to_end_passes_gate() -> None:
    calls: list[str] = []

    def fake(variant, _plan, train, evaluation):  # type: ignore[no-untyped-def]
        calls.append(variant.name)
        return _outcome(train_samples=len(train), eval_sample_count=len(evaluation))

    plan = BenchmarkPlan(
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        variants=(BASELINE, CHECKPOINT),
        subset_size=8,
        train_ratio=0.75,
        provenance=_provenance(),
    )
    outcome = run_benchmark(plan, _corpus(10), train_and_eval=fake, environment=_env())

    assert calls == ["baseline", "grad-ckpt"]
    assert outcome.sample_count == 8
    assert outcome.train_count + outcome.eval_count == 8
    assert outcome.holdout_leakage == 0
    assert outcome.gate_passed is True
    assert len(outcome.dataset_fingerprint) == 64
    payload = outcome.to_dict()
    assert payload["gate_passed"] is True
    assert len(payload["results"]) == 2
    assert payload["plan"]["provenance"]["dataset_revision"] == "b" * 40
    assert any(check["name"] == "provenance_recorded" for check in payload["gate"])


def test_run_benchmark_fails_promotion_gate_without_provenance() -> None:
    def fake(variant, _plan, train, evaluation):  # type: ignore[no-untyped-def]
        return _outcome(train_samples=len(train), eval_sample_count=len(evaluation))

    plan = BenchmarkPlan(model_name="m", variants=(BASELINE,), subset_size=8)
    outcome = run_benchmark(plan, _corpus(8), train_and_eval=fake, environment=_env())

    provenance_check = next(check for check in outcome.gate if check.name == "provenance_recorded")
    assert provenance_check.passed is False


# --------------------------------------------------------------------------------------
# The real TRL path, exercised with faked dependencies (no GPU, no heavy install)
# --------------------------------------------------------------------------------------


def _install_fake_training_stack(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cuda: bool,
) -> list[str]:
    synchronize_calls: list[str] = []

    class FakeDataset:
        @classmethod
        def from_list(cls, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return rows

    class FakeConfig:
        def __init__(self, **values: Any) -> None:
            self.values = values

    class FakeTrainer:
        def __init__(self, **values: Any) -> None:
            self.values = values
            self._eval_calls = 0

        def evaluate(self) -> dict[str, float]:
            self._eval_calls += 1
            return {"eval_loss": 2.0 if self._eval_calls == 1 else 1.4}

        def train(self) -> SimpleNamespace:
            return SimpleNamespace(metrics={"train_loss": 0.3})

    datasets_module = ModuleType("datasets")
    datasets_module.Dataset = FakeDataset  # type: ignore[attr-defined]
    trl_module = ModuleType("trl")
    trl_module.SFTConfig = FakeConfig  # type: ignore[attr-defined]
    trl_module.SFTTrainer = FakeTrainer  # type: ignore[attr-defined]
    peft_module = ModuleType("peft")
    peft_module.LoraConfig = FakeConfig  # type: ignore[attr-defined]

    torch_module = ModuleType("torch")
    torch_module.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: cuda,
        reset_peak_memory_stats=lambda: None,
        synchronize=lambda: synchronize_calls.append("synchronize"),
        max_memory_allocated=lambda: 1234,
        max_memory_reserved=lambda: 5678,
    )

    monkeypatch.setitem(sys.modules, "datasets", datasets_module)
    monkeypatch.setitem(sys.modules, "trl", trl_module)
    monkeypatch.setitem(sys.modules, "peft", peft_module)
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    return synchronize_calls


def test_trl_train_and_eval_records_gpu_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    synchronize_calls = _install_fake_training_stack(monkeypatch, cuda=True)
    plan = BenchmarkPlan(
        model_name="m",
        variants=(CHECKPOINT,),
        subset_size=4,
        provenance=_provenance(),
    )
    train = [{"prompt": "p1", "response": "r1"}, {"prompt": "p2", "response": "r2"}]
    evaluation = [{"prompt": "p3", "response": "r3"}]

    outcome = trl_train_and_eval(CHECKPOINT, plan, train, evaluation)

    assert outcome.train_loss == pytest.approx(0.3)
    assert outcome.base_eval_loss == pytest.approx(2.0)
    assert outcome.tuned_eval_loss == pytest.approx(1.4)
    assert outcome.train_samples == 2
    assert outcome.eval_sample_count == 1
    assert outcome.peak_allocated_bytes == 1234
    assert outcome.peak_reserved_bytes == 5678
    assert outcome.wall_time_s >= 0
    assert outcome.timing_synchronized is True
    assert synchronize_calls == ["synchronize", "synchronize"]


def test_trl_train_and_eval_without_cuda_reports_no_vram(monkeypatch: pytest.MonkeyPatch) -> None:
    synchronize_calls = _install_fake_training_stack(monkeypatch, cuda=False)
    plan = BenchmarkPlan(model_name="m", variants=(BASELINE,), subset_size=4)
    train = [{"prompt": "p1", "response": "r1"}]
    evaluation = [{"prompt": "p2", "response": "r2"}]

    outcome = trl_train_and_eval(BASELINE, plan, train, evaluation)

    assert outcome.peak_allocated_bytes is None
    assert outcome.peak_reserved_bytes is None
    assert outcome.timing_synchronized is False
    assert synchronize_calls == []
