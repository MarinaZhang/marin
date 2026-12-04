# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The soft-label distillation loss (``method_kd``): it must be Levanter's next-token cross-entropy when the teacher
is one-hot at temperature 1, zero when teacher and student agree, and the τ²-scaled KL at other temperatures."""

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
from levanter.layers.attention import AttentionMask
from levanter.models.llama import LlamaConfig, LlamaLMHeadModel
from levanter.models.lm_model import LmExample
from levanter.models.loss import next_token_loss, next_token_loss_weight

from experiments.contamination_resistance.method_kd import kd_loss, kd_loss_from_logits

Batch = hax.Axis("batch", 3)
Pos = hax.Axis("position", 8)
Vocab = hax.Axis("vocab", 16)


def _inputs(seed: int = 0):
    k_tok, k_logit, k_mask = jax.random.split(jax.random.PRNGKey(seed), 3)
    tokens = hax.named(jax.random.randint(k_tok, (Batch.size, Pos.size), 0, Vocab.size), (Batch, Pos))
    student = hax.named(jax.random.normal(k_logit, (Batch.size, Pos.size, Vocab.size)), (Batch, Pos, Vocab))
    loss_weight = hax.named(jax.random.bernoulli(k_mask, 0.7, (Batch.size, Pos.size)).astype(jnp.float32), (Batch, Pos))
    return tokens, student, loss_weight


def test_one_hot_teacher_at_temperature_one_is_cross_entropy():
    tokens, student, loss_weight = _inputs()
    next_ids = hax.named(jnp.roll(tokens.array, -1, axis=1), (Batch, Pos))
    teacher = 1e4 * hax.nn.one_hot(next_ids, Vocab)
    weight = next_token_loss_weight(Pos, loss_weight)

    kd = kd_loss_from_logits(student, teacher, weight, Vocab, temperature=1.0)
    ce = next_token_loss(Pos, Vocab, student, tokens, loss_weight=loss_weight)

    np.testing.assert_allclose(float(kd.array), float(ce.array), rtol=1e-5)


def test_matches_tau_squared_kl_reference():
    tokens, student, loss_weight = _inputs(1)
    teacher = hax.named(jax.random.normal(jax.random.PRNGKey(7), student.array.shape), student.axes)
    weight = next_token_loss_weight(Pos, loss_weight)
    tau = 2.0

    kd = kd_loss_from_logits(student, teacher, weight, Vocab, temperature=tau)

    log_s = jax.nn.log_softmax(np.asarray(student.array) / tau, axis=-1)
    log_t = jax.nn.log_softmax(np.asarray(teacher.array) / tau, axis=-1)
    kl = np.sum(np.exp(log_t) * (log_t - log_s), axis=-1) * tau**2
    w = np.asarray(weight.array)
    np.testing.assert_allclose(float(kd.array), float(np.sum(kl * w) / np.sum(w)), rtol=1e-5)


def test_teacher_equal_to_student_gives_zero():
    _, student, loss_weight = _inputs(2)
    weight = next_token_loss_weight(Pos, loss_weight)
    kd = kd_loss_from_logits(student, student, weight, Vocab, temperature=2.0)
    assert abs(float(kd.array)) < 1e-6


def _tiny_llama(seed: int) -> LlamaLMHeadModel:
    config = LlamaConfig(
        max_seq_len=Pos.size,
        hidden_dim=32,
        intermediate_dim=64,
        num_heads=2,
        num_kv_heads=2,
        num_layers=2,
        gradient_checkpointing=False,
    )
    return LlamaLMHeadModel.init(Vocab, config, key=jax.random.PRNGKey(seed))


def test_model_loss_is_zero_against_itself_and_positive_with_finite_grads_otherwise():
    tokens, _, loss_weight = _inputs(3)
    example = LmExample(tokens=tokens, loss_weight=loss_weight, attn_mask=AttentionMask.causal())
    student, teacher = _tiny_llama(0), _tiny_llama(1)

    assert abs(float(kd_loss(student, student, example, 2.0).array)) < 1e-5

    loss, grads = eqx.filter_value_and_grad(lambda m: kd_loss(m, teacher, example, 2.0).scalar())(student)
    assert float(loss) > 0
    leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))
    assert leaves and all(bool(jnp.all(jnp.isfinite(g))) for g in leaves)
