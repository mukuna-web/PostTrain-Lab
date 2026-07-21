from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from time import perf_counter
from typing import Any

from posttrain_lab.dataset import DatasetSplit, fingerprint_records, split_records
from posttrain_lab.environment import EnvironmentInfo, capture_environment

# Cap enforced by the collaboration handoff: at most three comparable variants so the
# whole Colab run stays inside the ~30 minute accelerator budget.
MAX_VARIANTS = 3
_IMMUTABLE_REVISION = re.compile(r"[0-9a-fA-F]{40,64}")


class BenchmarkError(ValueError):
    """Raised when a benchmark plan or measurement is internally inconsistent."""


@dataclass(frozen=True, slots=True)
class BenchmarkVariant:
    """One measurable configuration.

    Variants in a single plan must isolate exactly one performance hypothesis while
    holding the *effective* batch size (``per_device * grad_accum``) constant, so a
    difference in VRAM or throughput is attributable to the changed knob alone.
    """

    name: str
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    gradient_checkpointing: bool

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise BenchmarkError("variant name must be a non-empty string")
        if self.per_device_train_batch_size <= 0:
            raise BenchmarkError("per_device_train_batch_size must be positive")
        if self.gradient_accumulation_steps <= 0:
            raise BenchmarkError("gradient_accumulation_steps must be positive")

    @property
    def effective_batch_size(self) -> int:
        return self.per_device_train_batch_size * self.gradient_accumulation_steps

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["effective_batch_size"] = self.effective_batch_size
        return payload


@dataclass(frozen=True, slots=True)
class BenchmarkProvenance:
    """Immutable model and dataset identity recorded before a benchmark runs."""

    model_revision: str
    dataset_name: str
    dataset_config: str
    dataset_revision: str
    dataset_license: str
    dataset_source: str

    def __post_init__(self) -> None:
        text_fields = {
            "dataset_name": self.dataset_name,
            "dataset_config": self.dataset_config,
            "dataset_license": self.dataset_license,
            "dataset_source": self.dataset_source,
        }
        for field_name, value in text_fields.items():
            if not value.strip():
                raise BenchmarkError(f"{field_name} must be a non-empty string")
        revisions = {
            "model_revision": self.model_revision,
            "dataset_revision": self.dataset_revision,
        }
        for field_name, value in revisions.items():
            if _IMMUTABLE_REVISION.fullmatch(value) is None:
                raise BenchmarkError(
                    f"{field_name} must be an immutable 40-64 character hexadecimal revision"
                )

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BenchmarkPlan:
    """The full, reproducible description of a benchmark before it runs."""

    model_name: str
    variants: tuple[BenchmarkVariant, ...]
    subset_size: int
    train_ratio: float = 0.8
    seed: int = 42
    max_seq_length: int = 512
    learning_rate: float = 2e-5
    num_train_epochs: float = 1.0
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    provenance: BenchmarkProvenance | None = None

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise BenchmarkError("model_name must be a non-empty string")
        if not self.variants:
            raise BenchmarkError("a benchmark plan needs at least one variant")
        if len(self.variants) > MAX_VARIANTS:
            raise BenchmarkError(f"at most {MAX_VARIANTS} variants are allowed per plan")
        names = [variant.name for variant in self.variants]
        if len(set(names)) != len(names):
            raise BenchmarkError("variant names must be unique")
        effective = {variant.effective_batch_size for variant in self.variants}
        if len(effective) != 1:
            raise BenchmarkError(
                "all variants must share one effective batch size so comparisons "
                f"isolate a single hypothesis; saw {sorted(effective)}"
            )
        if self.subset_size <= 0:
            raise BenchmarkError("subset_size must be positive")
        if not 0 < self.train_ratio < 1:
            raise BenchmarkError("train_ratio must be between 0 and 1")
        if self.num_train_epochs <= 0:
            raise BenchmarkError("num_train_epochs must be positive")

    @property
    def effective_batch_size(self) -> int:
        return self.variants[0].effective_batch_size

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["variants"] = [variant.to_dict() for variant in self.variants]
        payload["effective_batch_size"] = self.effective_batch_size
        return payload


@dataclass(frozen=True, slots=True)
class TrainOutcome:
    """Raw numbers returned by a real (or faked) train-and-evaluate call."""

    train_loss: float
    base_eval_loss: float
    tuned_eval_loss: float
    wall_time_s: float
    train_samples: int
    eval_sample_count: int
    peak_allocated_bytes: int | None
    peak_reserved_bytes: int | None
    timing_synchronized: bool = False


@dataclass(frozen=True, slots=True)
class VariantResult:
    """A fully derived, report-ready measurement for one variant."""

    name: str
    effective_batch_size: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    gradient_checkpointing: bool
    wall_time_s: float
    train_samples: int
    throughput_samples_per_s: float
    peak_allocated_bytes: int | None
    peak_reserved_bytes: int | None
    train_loss: float
    base_eval_loss: float
    tuned_eval_loss: float
    eval_loss_delta: float
    base_perplexity: float
    tuned_perplexity: float
    eval_sample_count: int
    timing_synchronized: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GateCheck:
    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BenchmarkOutcome:
    environment: EnvironmentInfo
    plan: BenchmarkPlan
    dataset_fingerprint: str
    sample_count: int
    train_count: int
    eval_count: int
    holdout_leakage: int
    results: list[VariantResult] = field(default_factory=list)
    gate: list[GateCheck] = field(default_factory=list)

    @property
    def gate_passed(self) -> bool:
        return all(check.passed for check in self.gate)

    def to_dict(self) -> dict[str, Any]:
        return {
            "environment": self.environment.to_dict(),
            "plan": self.plan.to_dict(),
            "dataset_fingerprint": self.dataset_fingerprint,
            "sample_count": self.sample_count,
            "train_count": self.train_count,
            "eval_count": self.eval_count,
            "holdout_leakage": self.holdout_leakage,
            "results": [result.to_dict() for result in self.results],
            "gate": [check.to_dict() for check in self.gate],
            "gate_passed": self.gate_passed,
        }


# --------------------------------------------------------------------------------------
# Pure measurement math (no GPU, fully unit-testable)
# --------------------------------------------------------------------------------------


def throughput_samples_per_second(samples: float, seconds: float) -> float:
    """Samples processed per wall-clock second, guarding division by zero."""

    if seconds <= 0:
        return 0.0
    return samples / seconds


def perplexity(loss: float) -> float:
    """Exponentiate a cross-entropy loss, returning ``inf`` for non-finite input."""

    if not math.isfinite(loss):
        return math.inf
    try:
        return math.exp(loss)
    except OverflowError:
        return math.inf


def _canonical(record: Mapping[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def build_subset(
    records: list[dict[str, Any]],
    *,
    size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically choose ``size`` records independent of input order.

    Records are ranked by a seeded content hash, so the same corpus and seed always
    yield the same subset. Combined with :func:`fingerprint_records`, this makes the
    training slice content-addressable and reproducible.
    """

    if size <= 0:
        raise BenchmarkError("subset size must be positive")
    if not records:
        raise BenchmarkError("cannot build a subset from an empty corpus")
    ranked = sorted(
        records,
        key=lambda record: hashlib.sha256(f"{seed}:{_canonical(record)}".encode()).hexdigest(),
    )
    return ranked[: min(size, len(ranked))]


def holdout_leakage(train: Iterable[Mapping[str, Any]], evaluation: Iterable[Mapping[str, Any]]) -> int:
    """Count evaluation prompts that also appear in training.

    The evaluation gate requires this to be zero: a reported metric must not be scored
    on any example the model was trained on.
    """

    train_prompts = {str(record.get("prompt", "")) for record in train}
    eval_prompts = {str(record.get("prompt", "")) for record in evaluation}
    return len(train_prompts & eval_prompts)


def build_variant_result(
    variant: BenchmarkVariant,
    outcome: TrainOutcome,
    *,
    num_train_epochs: float = 1.0,
) -> VariantResult:
    """Combine a variant's configuration with its raw numbers into a derived result.

    Throughput is *processed* samples per wall-clock second, i.e. it counts every epoch's
    pass over the training set, so multi-epoch runs are not under-reported.
    """

    processed_samples = outcome.train_samples * num_train_epochs
    throughput = throughput_samples_per_second(processed_samples, outcome.wall_time_s)
    return VariantResult(
        name=variant.name,
        effective_batch_size=variant.effective_batch_size,
        per_device_train_batch_size=variant.per_device_train_batch_size,
        gradient_accumulation_steps=variant.gradient_accumulation_steps,
        gradient_checkpointing=variant.gradient_checkpointing,
        wall_time_s=outcome.wall_time_s,
        train_samples=outcome.train_samples,
        throughput_samples_per_s=throughput,
        peak_allocated_bytes=outcome.peak_allocated_bytes,
        peak_reserved_bytes=outcome.peak_reserved_bytes,
        train_loss=outcome.train_loss,
        base_eval_loss=outcome.base_eval_loss,
        tuned_eval_loss=outcome.tuned_eval_loss,
        eval_loss_delta=outcome.tuned_eval_loss - outcome.base_eval_loss,
        base_perplexity=perplexity(outcome.base_eval_loss),
        tuned_perplexity=perplexity(outcome.tuned_eval_loss),
        eval_sample_count=outcome.eval_sample_count,
        timing_synchronized=outcome.timing_synchronized,
    )


def correctness_gate(
    environment: EnvironmentInfo,
    results: list[VariantResult],
    *,
    holdout_leakage_count: int,
    equivalence_tolerance: float = 0.05,
) -> list[GateCheck]:
    """Evaluate the correctness/evaluation gate defined in the handoff.

    A performance win (lower VRAM, etc.) is only promotable when every check passes:
    real hardware was recorded, every training and evaluation loss is finite, the
    evaluation set is non-empty and disjoint from training, and — because the variants
    are meant to be mathematically equivalent — their tuned losses agree within a
    tolerance. Equivalence is skipped for a single-variant plan.
    """

    checks: list[GateCheck] = [
        GateCheck(
            name="hardware_recorded",
            passed=environment.cuda_available and environment.gpu_name is not None,
            detail=(
                f"gpu={environment.gpu_name!r} cuda={environment.cuda_available}"
            ),
        ),
        GateCheck(
            name="results_present",
            passed=bool(results),
            detail=f"{len(results)} variant result(s)",
        ),
        GateCheck(
            name="no_holdout_leakage",
            passed=holdout_leakage_count == 0,
            detail=f"{holdout_leakage_count} shared prompt(s)",
        ),
    ]

    finite_losses = all(
        math.isfinite(result.train_loss)
        and math.isfinite(result.tuned_eval_loss)
        and math.isfinite(result.base_eval_loss)
        for result in results
    )
    checks.append(
        GateCheck(
            name="losses_finite",
            passed=bool(results) and finite_losses,
            detail="all train/eval losses finite" if finite_losses else "non-finite loss present",
        )
    )

    nonempty_eval = all(result.eval_sample_count > 0 for result in results)
    checks.append(
        GateCheck(
            name="evaluation_nonempty",
            passed=bool(results) and nonempty_eval,
            detail="every variant evaluated at least one held-out sample",
        )
    )

    synchronized_timing = all(result.timing_synchronized for result in results)
    checks.append(
        GateCheck(
            name="timing_synchronized",
            passed=bool(results) and synchronized_timing,
            detail=(
                "every variant used CUDA-synchronized timing"
                if synchronized_timing
                else "one or more variants lacked CUDA-synchronized timing"
            ),
        )
    )

    if len(results) >= 2:
        tuned = [result.tuned_eval_loss for result in results]
        spread = max(tuned) - min(tuned) if all(math.isfinite(value) for value in tuned) else math.inf
        checks.append(
            GateCheck(
                name="variant_equivalence",
                passed=spread <= equivalence_tolerance,
                detail=f"tuned eval-loss spread {spread:.4f} <= tol {equivalence_tolerance:.4f}",
            )
        )

    return checks


# --------------------------------------------------------------------------------------
# Orchestration (thin; the real training call is injected and defaults to TRL)
# --------------------------------------------------------------------------------------

TrainAndEval = Callable[
    [BenchmarkVariant, BenchmarkPlan, list[dict[str, Any]], list[dict[str, Any]]],
    TrainOutcome,
]


def measure_variant(
    variant: BenchmarkVariant,
    plan: BenchmarkPlan,
    split: DatasetSplit,
    *,
    train_and_eval: TrainAndEval,
) -> VariantResult:
    """Run one variant through the (injected) trainer and derive its result."""

    outcome = train_and_eval(variant, plan, split.train, split.evaluation)
    return build_variant_result(variant, outcome, num_train_epochs=plan.num_train_epochs)


def run_benchmark(
    plan: BenchmarkPlan,
    corpus: list[dict[str, Any]],
    *,
    train_and_eval: TrainAndEval | None = None,
    environment: EnvironmentInfo | None = None,
    equivalence_tolerance: float = 0.05,
) -> BenchmarkOutcome:
    """Execute a full benchmark plan and evaluate the correctness gate.

    ``train_and_eval`` defaults to the real TRL path but is injectable so the entire
    pipeline — subset, split, per-variant measurement, and gate — is exercised in
    tests without a GPU or the training stack.
    """

    trainer = train_and_eval if train_and_eval is not None else trl_train_and_eval
    env = environment if environment is not None else capture_environment()

    subset = build_subset(corpus, size=plan.subset_size, seed=plan.seed)
    fingerprint = fingerprint_records(subset)
    split = split_records(subset, train_ratio=plan.train_ratio, seed=plan.seed)
    leakage = holdout_leakage(split.train, split.evaluation)

    results = [measure_variant(variant, plan, split, train_and_eval=trainer) for variant in plan.variants]
    gate = correctness_gate(
        env,
        results,
        holdout_leakage_count=leakage,
        equivalence_tolerance=equivalence_tolerance,
    )
    provenance = plan.provenance
    gate.insert(
        1,
        GateCheck(
            name="provenance_recorded",
            passed=provenance is not None,
            detail=(
                "immutable model and dataset revisions recorded"
                if provenance is not None
                else "immutable model and dataset provenance absent"
            ),
        ),
    )
    return BenchmarkOutcome(
        environment=env,
        plan=plan,
        dataset_fingerprint=fingerprint,
        sample_count=len(subset),
        train_count=len(split.train),
        eval_count=len(split.evaluation),
        holdout_leakage=leakage,
        results=results,
        gate=gate,
    )


def _sft_text_rows(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {"text": f"User: {row['prompt']}\nAssistant: {row['response']}"} for row in records
    ]


def trl_train_and_eval(
    variant: BenchmarkVariant,
    plan: BenchmarkPlan,
    train_records: list[dict[str, Any]],
    evaluation_records: list[dict[str, Any]],
) -> TrainOutcome:
    """Real LoRA SFT train-and-evaluate for one variant.

    This is the only GPU/dependency-heavy function in the module. It is intentionally
    thin and mirrors ``trl_backend.run_training``: dependencies are imported lazily so
    the package stays importable without the training extra, and the surrounding pure
    logic is what carries the reproducibility guarantees.

    The trainer argument names (``max_length``, ``gradient_checkpointing_kwargs``) track
    the TRL version pinned by the ``training`` extra and are a deliberate review/Colab
    validation point — see COLLABORATION_LEDGER.md.
    """

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    checkpoint_kwargs = {"use_reentrant": False} if variant.gradient_checkpointing else None
    model_init_kwargs: dict[str, Any] | None = None
    if plan.provenance is not None:
        model_init_kwargs = {
            "revision": plan.provenance.model_revision,
            "token": False,
        }
    args = SFTConfig(
        output_dir=f"artifacts/benchmark-{variant.name}",
        num_train_epochs=plan.num_train_epochs,
        learning_rate=plan.learning_rate,
        per_device_train_batch_size=variant.per_device_train_batch_size,
        per_device_eval_batch_size=variant.per_device_train_batch_size,
        gradient_accumulation_steps=variant.gradient_accumulation_steps,
        gradient_checkpointing=variant.gradient_checkpointing,
        gradient_checkpointing_kwargs=checkpoint_kwargs,
        max_length=plan.max_seq_length,
        seed=plan.seed,
        dataset_text_field="text",
        eval_strategy="no",
        logging_strategy="no",
        save_strategy="no",
        report_to="none",
        model_init_kwargs=model_init_kwargs,
    )
    lora = LoraConfig(
        r=plan.lora_r,
        lora_alpha=plan.lora_alpha,
        lora_dropout=plan.lora_dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    train_dataset = Dataset.from_list(_sft_text_rows(train_records))
    eval_dataset = Dataset.from_list(_sft_text_rows(evaluation_records))

    trainer = SFTTrainer(
        model=plan.model_name,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=lora,
    )

    base_metrics = trainer.evaluate()
    if cuda:
        torch.cuda.synchronize()
    start = perf_counter()
    train_result = trainer.train()
    if cuda:
        torch.cuda.synchronize()
    wall_time_s = perf_counter() - start
    tuned_metrics = trainer.evaluate()

    peak_allocated = int(torch.cuda.max_memory_allocated()) if cuda else None
    peak_reserved = int(torch.cuda.max_memory_reserved()) if cuda else None

    return TrainOutcome(
        train_loss=float(train_result.metrics.get("train_loss", math.nan)),
        base_eval_loss=float(base_metrics.get("eval_loss", math.nan)),
        tuned_eval_loss=float(tuned_metrics.get("eval_loss", math.nan)),
        wall_time_s=wall_time_s,
        train_samples=len(train_records),
        eval_sample_count=len(evaluation_records),
        peak_allocated_bytes=peak_allocated,
        peak_reserved_bytes=peak_reserved,
        timing_synchronized=cuda,
    )
