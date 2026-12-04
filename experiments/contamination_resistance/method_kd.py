# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Soft-label (logit) distillation on the GSM8K laundering pair.

The sequence-level laundering students (``p1_distill``, ``distill-x1-lr5e-6-{A,B}``, round 1's C4a) fine-tune clean
Llama-3.1-8B-Instruct on the P1 filler plus teacher h's sampled answers to the 7,473 GSM8K train questions, where
teacher h is C1's half-h run (``self-x4-lr5e-6-{A,B}``). The soft-label students ``kd-x1-lr5e-6-{A,B}`` use exactly
those rows, steps, learning rate, batch, sequence length, export and eval; only the loss changes (Luo et al. 2026,
Mansurov et al. 2025): forward KL from the teacher's next-token distribution to the student's at temperature
``TEMPERATURE``, times ``TEMPERATURE**2``, with α = 1 (no hard-label term), on every position the cross-entropy
would weight (the assistant tokens of every row, filler included). The teacher's full-vocabulary distribution comes
from a forward pass of the frozen teacher (bf16) inside the same training step.

The teacher is passed to Levanter's jitted train step as a keyword argument, so the train state, checkpoints and
HF export hold only the student: ``exp_p1.export_step`` and ``exp_p1.eval_step`` apply unchanged.

A data-seed replicate (``--seed 1``; lead 2026-12-02 00:50, Q8) keeps the teachers and their sampled answers and
draws the seed's own filler sample and row order, as every P1 seed (``p1_distill.build_student_rows``; its
``student_rows`` builds replicate seeds only for D2, so :func:`replicate_rows` builds the step here). Its students are
``kd-x1-lr5e-6-s1-{A,B}``, rows ``train-data/kd-x1-lr5e-6-s1-{A,B}``. Temporary checkpoints every
:data:`SAVE_MINUTES` minutes (seed 0 ran with the launcher's 30 and lost two attempts of student A to preemption).

``--stage text --seed 1`` (card KD-s1-text, 2026-12-02) trains the sampled-text students of that data seed on the
same rows with round 1's recipe unchanged (``exp_p1.run_eval``, cross-entropy), under the P1 keys
``distill-x1-lr5e-6-s1-{A,B}``, so soft − text at seed 1 differs only in the loss. Seed 2 (card KD-s2, 2026-12-02)
repeats both channels the same way: ``--stage rows --seed 2``, then ``--stage students --seed 2`` and
``--stage text --seed 2``.

\b
  # smoke: 50 steps of student A, export, eval on 50 items
  uv run --no-sync iris --cluster=marin job run --no-wait --no-preemptible --priority interactive --cpu 1 --memory 4G \\
      --enable-extra-resources --region us-central1 --extra cpu --job-name cr-r2-s-kd-smoke -e WANDB_API_KEY ... \\
      -- python -m experiments.contamination_resistance.method_kd --stage smoke --seed 0
  # the pair (both halves) with export and eval
  ... -- python -m experiments.contamination_resistance.method_kd --stage students --seed 0
  # the seed-1 replicate's rows only (CPU), then its pair
  ... -- python -m experiments.contamination_resistance.method_kd --stage rows --seed 1
  ... -- python -m experiments.contamination_resistance.method_kd --stage students --seed 1
  # the seed-1 sampled-text students on the same rows (CE; round 1's sequence-level recipe)
  ... -- python -m experiments.contamination_resistance.method_kd --stage text --seed 1
"""

import argparse
import dataclasses
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta

import haliax as hax
import jax
import jax.numpy as jnp
import jax.random as jrandom
import levanter
import levanter.tracker
from fray.types import ResourceConfig
from haliax import Axis, NamedArray
from haliax.partitioning import named_jit, round_axis_for_partitioning
from levanter import callbacks
from levanter.adaptor import AdaptorExportConfig, NoAdaptorConfig
from levanter.callbacks import StepInfo
from levanter.checkpoint import CheckpointerConfig
from levanter.compat.hf_checkpoints import HFCompatConfig, build_generation_config
from levanter.data.text.datasets import LmDataConfig
from levanter.field_dtype_overrides import hf_load_dtype
from levanter.main.train_lm import TrainLmConfig
from levanter.models.lm_model import LmExample, LmHeadModel, split_activations
from levanter.models.loss import next_token_loss_weight
from levanter.trainer import Trainer
from levanter.utils.jax_utils import parameter_count
from levanter.utils.tree_utils import inference_mode
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, StepContext, run
from marin.execution.remote import remote
from marin.training.training import TrainLmOnPodConfig, _apply_env_to_process, _prepare_training_run

from experiments.contamination_resistance.chat_eval import load_tokenizer_serialized
from experiments.contamination_resistance.exp_gsm8k import PLACEMENTS, check_paths, check_staged
from experiments.contamination_resistance.exp_p1 import (
    P1_PREFIX,
    base_model_path,
    clean_eval,
    data_step,
    eval_step,
    export_step,
    run_eval,
)
from experiments.contamination_resistance.p1 import FILLER_ROWS, RUN_VERSION, Half, Run, num_train_steps, pair_runs
from experiments.contamination_resistance.p1_data import RUN_ROWS_DIR, p1_sft_spec
from experiments.contamination_resistance.p1_distill import (
    BASE,
    REGION,
    StudentRowsConfig,
    build_student_rows,
    distilled_conversations,
    samples_path,
    student_rows,
    teacher_runs,
    teacher_step,
)
from experiments.sft.launcher import ArtifactDatasetSpec, HFModel, SFTSpec, sft_step

logger = logging.getLogger(__name__)

TEMPERATURE = 2.0  # Luo et al. / Mansurov et al.: τ = 2, α = 1
SEQUENCE_PAIR = "distill-x1-lr5e-6"  # the sequence-level laundering pair whose rows, recipe and teachers are reused
TEACHER_PAIR = "self-x4-lr5e-6"  # C1: teacher h = the run that saw half h
KD_PAIR = "kd-x1-lr5e-6"
SMOKE_STEPS = 50
SMOKE_EVAL_ITEMS = 50
SEEDS = (0, 1, 2)  # data seeds: 0 = the sequence-level pair's rows; 1, 2 = replicates (lead 12-02 00:50; card KD-s2)
SAVE_MINUTES = 8  # temporary checkpoints, so a preempted student resumes instead of restarting


# --------------------------------------------------------------------------------------------------- the loss


def kd_loss_from_logits(
    student_logits: NamedArray,
    teacher_logits: NamedArray,
    weight: NamedArray,
    Vocab: Axis,
    temperature: float,
) -> NamedArray:
    """Weighted mean over positions of ``temperature**2 * KL(teacher || student)`` at ``temperature``.

    ``weight`` is the next-token weight of each position (``next_token_loss_weight``), so the positions and the
    normalisation are those of Levanter's next-token cross-entropy: with a one-hot teacher and ``temperature`` 1 the
    value is that cross-entropy.
    """
    log_p_student = hax.nn.log_softmax(student_logits.astype(jnp.float32) / temperature, axis=Vocab)
    log_p_teacher = hax.nn.log_softmax(teacher_logits.astype(jnp.float32) / temperature, axis=Vocab)
    kl = hax.sum(hax.exp(log_p_teacher) * (log_p_teacher - log_p_student), axis=Vocab)
    return hax.nn.loss.reduce_loss(kl * temperature**2, hax.mean, None, weight=weight.astype(jnp.float32))


def logits(model: LmHeadModel, example: LmExample, key=None) -> tuple[NamedArray, NamedArray | float]:
    activations, aux = split_activations(model.activations(example.tokens, example.attn_mask, key=key))
    return hax.dot(activations, model.get_lm_head(), axis=model.Embed), aux


def kd_loss(student: LmHeadModel, teacher: LmHeadModel, example: LmExample, temperature: float, key=None) -> NamedArray:
    """The soft-label loss of ``student`` against the frozen ``teacher`` on one batch (plus the student's aux loss)."""
    student_logits, aux = logits(student, example, key=key)
    teacher_logits, _ = logits(teacher, example)
    Pos = student_logits.resolve_axis(student.Pos.name)
    weight = next_token_loss_weight(Pos, example.loss_weight)
    teacher_logits = jax.tree_util.tree_map(jax.lax.stop_gradient, teacher_logits)
    return kd_loss_from_logits(student_logits, teacher_logits, weight, student.Vocab, temperature) + aux


# --------------------------------------------------------------------------------------------------- the trainer


@dataclass(frozen=True)
class KdTrainConfig:
    train: TrainLmConfig  # the sequence-level student's config (data, recipe, init, export)
    teacher_path: str  # HF directory of the teacher
    temperature: float


def load_teacher(config: TrainLmConfig, teacher_path: str, tokenizer, trainer: Trainer) -> LmHeadModel:
    """The frozen teacher in the compute dtype, sharded like the student's parameters (same architecture and
    vocabulary as the student: both are Llama-3.1-8B-Instruct)."""
    converter = config.model.hf_checkpoint_converter().replaced(reference_checkpoint=teacher_path, tokenizer=tokenizer)
    if config.pad_tokenizer_to_match_model:
        converter = converter.with_tokenizer_padded_to_match_model()
    teacher = converter.load_pretrained(
        config.model.model_type,
        config=config.model,
        axis_mapping=trainer.parameter_axis_mapping,
        dtype=hf_load_dtype(trainer.mp),
    )
    teacher = inference_mode(teacher, True)
    return named_jit(trainer.mp.cast_to_compute, trainer.parameter_axis_mapping)(teacher)


def kd_main(kd: KdTrainConfig) -> None:
    """``levanter.main.train_lm.main`` for an HF-initialised full fine-tune, with the soft-label loss.

    Kept to what the P1 SFT configs use (HF init with ``use_hf_model_config``, no adapter, no eval sets); anything
    else raises.
    """
    config = kd.train
    if not config.initialize_from_hf or not config.use_hf_model_config:
        raise ValueError("kd_main expects an HF-initialised config with use_hf_model_config")
    if not isinstance(config.adapter, NoAdaptorConfig) or config.trainer.initialize_from is not None:
        raise ValueError("kd_main supports full fine-tuning from HF only")
    tokenizer = config.data.the_tokenizer
    assert isinstance(config.model, HFCompatConfig)
    converter = config.model.hf_checkpoint_converter().replaced(
        reference_checkpoint=config.initialize_from_hf, tokenizer=tokenizer
    )
    if config.pad_tokenizer_to_match_model:
        converter = converter.with_tokenizer_padded_to_match_model()
    config = dataclasses.replace(config, model=converter.config_from_hf_config(converter.default_hf_config))

    levanter.trainer.initialize(config)
    optimizer = config.optimizer.build(config.trainer.num_train_steps)

    def loss_function(model: LmHeadModel, example: LmExample, *, teacher: LmHeadModel, key=None):
        return kd_loss(model, teacher, example, kd.temperature, key=key)

    with Trainer(config.trainer, optimizer, loss_function) as trainer:
        data_key, _, model_key, training_key = jrandom.split(jrandom.PRNGKey(config.trainer.seed), 4)
        if config.data_seed is not None:
            data_key = jrandom.PRNGKey(config.data_seed)
        parameter_axis_mapping = trainer.parameter_axis_mapping
        Pos = config.model.max_Pos.resize(config.train_seq_len or config.model.max_seq_len)
        Vocab = round_axis_for_partitioning(Axis("vocab", len(tokenizer)), parameter_axis_mapping)
        train_dataset = config.data.train_set(Pos, config.trainer.batch_schedule, key=data_key)
        if config.data.tagged_eval_sets(Pos):
            raise ValueError("kd_main runs no eval sets (the P1 SFT configs have none)")

        _, resuming = trainer.checkpoint_load_plan()
        if resuming:
            state = trainer.initial_state(training_key, model_init=lambda: config.model.build(Vocab, key=model_key))
        else:
            student = converter.load_pretrained(
                config.model.model_type,
                config=config.model,
                axis_mapping=parameter_axis_mapping,
                dtype=hf_load_dtype(trainer.mp),
            )
            student = named_jit(trainer.mp.cast_to_param, parameter_axis_mapping)(student)
            state = trainer.initial_state(training_key, model=student)
        teacher = load_teacher(config, kd.teacher_path, tokenizer, trainer)
        levanter.tracker.log_summary({"parameter_count": parameter_count(state.model), "kd/temperature": kd.temperature})

        flops_per_token = config.model.flops_per_token(len(tokenizer), Pos.size)
        flops_per_example = 3 * flops_per_token * Pos.size if flops_per_token is not None else None
        trainer.add_hook(
            callbacks.log_performance_stats(Pos.size, trainer.config.batch_schedule, flops_per_example), every=1
        )
        config.adapter.install_export_hooks(
            trainer=trainer,
            converter=converter,
            tokenizer=tokenizer,
            export=AdaptorExportConfig(
                hf_save_path=config.hf_save_path,
                hf_upload=config.hf_upload,
                hf_save_steps=config.hf_save_steps,
                hf_save_dtype=config.hf_save_dtype,
                generation_config=build_generation_config(tokenizer, config.hf_generation_eos_token_ids),
                chat_template=config.hf_save_chat_template,
                peft_save_path=None,
                peft_hf_upload=None,
                merged_hf_save_path=None,
                merged_hf_upload=None,
            ),
        )

        # Trainer.train without its kwargs-free train_step call: the teacher rides along as a traced argument.
        loader = trainer.data_loader(train_dataset).iter_from_step(int(state.step))
        info = None
        for example in loader:
            if int(state.step) >= trainer.num_train_steps:
                break
            info = trainer.train_step(state, example, teacher=teacher)
            state = info.state
        if info is None:  # resumed from the final checkpoint (as Trainer.train: run the final hooks only)
            if int(state.step) < trainer.num_train_steps:
                raise RuntimeError("no training step ran")
            info = StepInfo(state, 0.0, 0.0, _event_handler=trainer.hooks.emit_event)
        trainer.run_hooks(info, force=True)
    trainer.tracker.finish()


# --------------------------------------------------------------------------------------------------- launcher wiring


@dataclass(frozen=True)
class KdOnPodConfig:
    pod: TrainLmOnPodConfig
    teacher_path: str
    temperature: float


def run_kd_on_pod(config: KdOnPodConfig) -> None:
    """``marin.training.training.run_levanter_train_lm`` with :func:`kd_main` as the main."""
    _, train_config, env = _prepare_training_run(config.pod)
    _apply_env_to_process(env)
    kd_main(KdTrainConfig(train=train_config, teacher_path=config.teacher_path, temperature=config.temperature))


def _kd_train_job(config: KdOnPodConfig) -> None:
    remote(run_kd_on_pod, resources=config.pod.resources)(config)


@dataclass(frozen=True)
class KdModelSource:
    """An SFT ``ModelSource``: the student's HF source, trained with the soft-label loss against ``teacher_path``."""

    student: HFModel
    teacher_path: str
    temperature: float

    def tokenizer_cache_key(self) -> str:
        return self.student.tokenizer_cache_key()

    def resolve_tokenizer(self, ctx: StepContext) -> str:
        return self.student.resolve_tokenizer(ctx)

    @property
    def run(self) -> Callable[..., None]:
        return _kd_train_job

    def init_deps(self) -> tuple[ArtifactStep, ...]:
        return self.student.init_deps()

    def build_train_config(
        self, ctx: StepContext, spec: SFTSpec, data_config: LmDataConfig, resources: ResourceConfig, num_train_steps: int
    ) -> KdOnPodConfig:
        pod = self.student.build_train_config(ctx, spec, data_config, resources, num_train_steps)
        return KdOnPodConfig(pod=pod, teacher_path=self.teacher_path, temperature=self.temperature)


def teacher_path(half: Half) -> str:
    teacher = next(r for r in pair_runs(TEACHER_PAIR) if r.half == half)
    placement = PLACEMENTS[REGION]
    return f"{placement.bucket}/{P1_PREFIX}/hf/{teacher.base.value}/{teacher.key}/{RUN_VERSION}"


def kd_key(half: Half, seed: int) -> str:
    """``kd-x1-lr5e-6[-s<seed>]-<half>``, the P1 key convention (seed 0 has no suffix)."""
    return f"{KD_PAIR}{'' if seed == 0 else f'-s{seed}'}-{half.value}"


def sequence_student(half: Half, seed: int) -> Run:
    """The sequence-level laundering student of ``half`` at data ``seed`` (its rows, recipe and teacher)."""
    seed_zero = next(r for r in pair_runs(SEQUENCE_PAIR) if r.half == half)
    return dataclasses.replace(seed_zero, seed=seed)


def replicate_rows(half: Half, seed: int) -> tuple[ArtifactStep, ArtifactStep, int]:
    """The rows step at data ``seed`` ≠ 0, the P1 data step and the row count: teacher h's kept answers (the seed-0
    decode) plus the seed's own filler sample, shuffled with the seed (``p1_distill.build_student_rows``)."""
    if seed == 0:
        raise ValueError("seed 0 uses the sequence-level pair's rows (p1_distill.student_rows)")
    student = sequence_student(half, seed)
    placement = PLACEMENTS[REGION]
    data = data_step(placement, clean_eval(placement, None, "evals", BASE), BASE)
    teacher = teacher_step(teacher_runs()[half], None)
    tokenizer = load_tokenizer_serialized(base_model_path(BASE, placement))
    num_rows = FILLER_ROWS + len(distilled_conversations(tokenizer, samples_path(teacher), None, student))
    logger.info("%s (rows of %s): %d rows in all", kd_key(half, seed), student.key, num_rows)
    rows = ArtifactStep(
        name=f"{P1_PREFIX}/train-data/{kd_key(half, seed)}",
        version=RUN_VERSION,
        artifact_type=Artifact,
        run=remote(build_student_rows, resources=placement.cpu_resources),
        build_config=lambda ctx: StudentRowsConfig(
            data_path=ctx.artifact_path(data),
            tokenizer_path=base_model_path(BASE, placement),
            teacher_path=os.path.join(ctx.artifact_path(teacher), "samples.jsonl.gz"),
            leaked_path=None,
            student=student,
            num_rows=num_rows,
            output_path=ctx.output_path,
        ),
        deps=(data, teacher),
    )
    return rows, data, num_rows


def kd_rows(half: Half, seed: int) -> tuple[ArtifactStep, ArtifactStep, int, str]:
    """The student's rows step, the P1 data step, the row count and the dataset slug (its own token cache)."""
    if seed == 0:
        rows, data, num_rows = student_rows(sequence_student(half, 0))
        return rows, data, num_rows, f"p1-{sequence_student(half, 0).key}"
    rows, data, num_rows = replicate_rows(half, seed)
    return rows, data, num_rows, f"p1-{kd_key(half, seed)}"


def kd_student_eval(half: Half, *, seed: int, steps: int | None, eval_items: int | None) -> ArtifactStep:
    """Student ``kd-x1-lr5e-6[-s<seed>]-<half>``: the sequence-level student's spec with the soft-label model source,
    then the P1 export and eval. ``steps=None`` = one epoch, as the sequence-level student."""
    student = sequence_student(half, seed)
    rows, data, num_rows, slug = kd_rows(half, seed)
    placement = PLACEMENTS[REGION]
    init_path = base_model_path(BASE, placement)
    key = kd_key(half, seed) + ("" if steps is None else f"-smoke{steps}")
    spec = p1_sft_spec(
        name=f"{P1_PREFIX}/sft/{BASE.value}/{key}",
        version=RUN_VERSION,
        base=BASE,
        base_model_path=init_path,
        lr=student.lr,
        num_train_steps=steps or num_train_steps(num_rows),
        data=ArtifactDatasetSpec(slug=slug, artifact=rows, train_glob=f"{RUN_ROWS_DIR}/*.jsonl.gz", weight=1.0),
    )
    spec = dataclasses.replace(
        spec,
        model=KdModelSource(student=spec.model, teacher_path=teacher_path(half), temperature=TEMPERATURE),
        checkpointer=CheckpointerConfig(
            save_interval=timedelta(minutes=SAVE_MINUTES), keep=None, keep_last_temporary_checkpoints=1
        ),
    )
    trained = sft_step(spec, ResourceConfig.with_tpu(placement.sft_tpu, regions=[placement.region]))
    exported = export_step(student, key, placement, trained, init_path)
    return eval_step(
        f"{P1_PREFIX}/evals/{BASE.value}/{key}",
        RUN_VERSION,
        BASE,
        lambda ctx: ctx.artifact_path(exported),
        placement,
        probe=data,
        num_items=eval_items,
        deps=(exported, data),
    )


def text_student_eval(half: Half, seed: int) -> ArtifactStep:
    """The sampled-text student ``distill-x1-lr5e-6-s<seed>-<half>`` on the soft-label replicate's rows (round 1's
    sequence-level recipe, cross-entropy), then the P1 export and eval."""
    if seed == 0:
        raise ValueError("seed 0's sampled-text pair is round 1's distill-x1-lr5e-6 (p1_distill)")
    rows, data, num_rows = replicate_rows(half, seed)
    return run_eval(sequence_student(half, seed), PLACEMENTS[REGION], data, rows, num_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "rows", "students", "text"), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True, help="data seed (filler sample, row order)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.stage == "smoke":
        steps = [kd_student_eval(Half.A, seed=args.seed, steps=SMOKE_STEPS, eval_items=SMOKE_EVAL_ITEMS)]
    elif args.stage == "rows":
        steps = [kd_rows(half, args.seed)[0] for half in Half]
    elif args.stage == "text":
        steps = [text_student_eval(half, args.seed) for half in Half]
    else:
        steps = [kd_student_eval(half, seed=args.seed, steps=None, eval_items=None) for half in Half]
    placement = PLACEMENTS[REGION]
    check_paths(steps, placement)
    check_staged(base_model_path(BASE, placement))
    if args.dry_run:
        return
    run(*steps, max_concurrent=2)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
