"""Experimental masked-loss update used only by the A/B objective probe."""
from __future__ import annotations

import math

from Core.ozo_core import OzoCore


def train_sequence_with_loss_mask(
    core: OzoCore,
    sequence: list[int],
    loss_start: int,
    loss_end: int,
) -> float:
    """Train selected next-token positions while backpropagating through context.

    loss_start/loss_end are prediction-step indices in [0, len(sequence)-1).
    Recurrent states for every context token are still computed and receive
    gradients propagated backward from the selected target positions.
    """
    tokens = core._validate_tokens(sequence)
    steps = len(tokens) - 1
    if (isinstance(loss_start, bool) or not isinstance(loss_start, int)
            or isinstance(loss_end, bool) or not isinstance(loss_end, int)
            or not 0 <= loss_start < loss_end <= steps):
        raise ValueError("loss mask must select a non-empty valid prediction range")

    previous_states = [[0.0] * core.hidden_size]
    hidden_states = []
    probabilities = []
    for token in tokens[:-1]:
        hidden, probs = core._step(token, previous_states[-1])
        hidden_states.append(hidden)
        previous_states.append(hidden)
        probabilities.append(probs)

    selected_steps = loss_end - loss_start
    loss = 0.0
    output_grads = [[0.0] * core.vocab_size for _ in range(steps)]
    for time_index in range(loss_start, loss_end):
        target = tokens[time_index + 1]
        probs = probabilities[time_index]
        loss -= math.log(max(probs[target], 1e-12))
        grad = output_grads[time_index]
        for token_id, probability in enumerate(probs):
            grad[token_id] = probability / selected_steps
        grad[target] -= 1.0 / selected_steps
    loss /= selected_steps

    grad_w_o = [[0.0] * core.hidden_size for _ in range(core.vocab_size)]
    grad_b_o = [0.0] * core.vocab_size
    grad_w_x = [[0.0] * core.vocab_size for _ in range(core.hidden_size)]
    grad_w_h = [[0.0] * core.hidden_size for _ in range(core.hidden_size)]
    grad_b_h = [0.0] * core.hidden_size
    grad_hidden = [[0.0] * core.hidden_size for _ in range(steps)]

    for time_index in range(steps):
        for token_id in range(core.vocab_size):
            gradient = output_grads[time_index][token_id]
            grad_b_o[token_id] += gradient
            for hidden_index in range(core.hidden_size):
                grad_w_o[token_id][hidden_index] += (
                    gradient * hidden_states[time_index][hidden_index]
                )
                grad_hidden[time_index][hidden_index] += (
                    core.w_o[token_id][hidden_index] * gradient
                )

    grad_next_raw = [0.0] * core.hidden_size
    for time_index in range(steps - 1, -1, -1):
        raw_grad = []
        for hidden_index in range(core.hidden_size):
            total_grad = grad_hidden[time_index][hidden_index]
            for next_index in range(core.hidden_size):
                total_grad += (
                    core.w_h[next_index][hidden_index] * grad_next_raw[next_index]
                )
            raw = total_grad * (
                1.0 - hidden_states[time_index][hidden_index] ** 2
            )
            raw_grad.append(raw)
            grad_b_h[hidden_index] += raw
            grad_w_x[hidden_index][tokens[time_index]] += raw
            for previous_index in range(core.hidden_size):
                grad_w_h[hidden_index][previous_index] += (
                    raw * previous_states[time_index][previous_index]
                )
        grad_next_raw = raw_grad

    learning_rate = core.learning_rate
    for token_id in range(core.vocab_size):
        core.b_o[token_id] -= learning_rate * grad_b_o[token_id]
        for hidden_index in range(core.hidden_size):
            core.w_o[token_id][hidden_index] -= (
                learning_rate * grad_w_o[token_id][hidden_index]
            )
    for hidden_index in range(core.hidden_size):
        core.b_h[hidden_index] -= learning_rate * grad_b_h[hidden_index]
        for token_id in range(core.vocab_size):
            core.w_x[hidden_index][token_id] -= (
                learning_rate * grad_w_x[hidden_index][token_id]
            )
        for previous_index in range(core.hidden_size):
            core.w_h[hidden_index][previous_index] -= (
                learning_rate * grad_w_h[hidden_index][previous_index]
            )
    return loss
