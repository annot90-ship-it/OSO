# Ozo Core — experimental prototype 0.2

This directory contains a small recurrent neural-core experiment and its provenance-aware memory component. It is intentionally inspectable and dependency-free.

## Neural core
- recurrent state across an input sequence;
- next-token prediction;
- backpropagation through a short sequence for controlled offline toy training;
- bounded fast adaptation through a separate output-bias state;
- a core-level gate that permits fast adaptation only from an explicitly confirmed memory record;
- decay/reset of fast state;
- checkpoint save/restore.

## Memory component
- bounded working-memory queue;
- explicit confirmation before consolidation into long-term memory;
- source, confidence, type and optional key retained with each record;
- keyed contradictions are surfaced as conflicts instead of silently replacing prior knowledge;
- selective forget/restore without physically erasing the record;
- pending index that protects confirmed records from working-queue eviction;
- `Core/ozo_tokenizer.py`: deterministic, reversible UTF-8 byte-token baseline (260 fixed IDs), including Russian text and arbitrary Unicode;
- `Core/ozo_learning.py`: split-isolated learning/exam dataset reader, student views without answer keys, and exact normalized-answer grading;
- memory included in core checkpoint save/restore.

## Important limits
- This is not a useful Russian language model and does not infer semantic facts from arbitrary text.
- Memory is a provenance-aware record store, not a learned semantic memory network.
- The tokenizer is byte-level only: it preserves text exactly but does not perform word/subword segmentation or provide semantic understanding.
- The baseline dataset in `Experiments/datasets/ru_learning_baseline_v1.json` is synthetic and tiny; it tests the experiment contract, not language competence.
- Exam grading currently checks exact answers after case/whitespace normalization; it is not semantic evaluation.
- No audio/video path, external dataset, pretrained weights or phone benchmark is included.
- The memory component does not update neural parameters.
- No persistent training run or trained-weight artifact is produced by the tests.

Run: `python -m unittest discover -s Tests -v`.


## Transfer and retention evaluator (0.12.0)
- `Core/ozo_evaluation.py` keeps transfer tasks separate from the regression split.
- Exact-answer tasks are scored only by normalized exact match.
- Explanation tasks are sent to manual review; their rubric and answer keys are hidden from the student view.
- `compare_regression()` compares correct regression items before and after an experiment and reports lost exact-match items.
- The evaluator always marks semantic understanding as `not_evaluated`; it does not train OzoCore or modify weights.
- Dataset: `Experiments/datasets/ru_transfer_retention_v1.json`; synthetic and authored for tests.


## Approved lesson intake (0.13.0)
- `Core/ozo_lesson.py` accepts a structured lesson containing a skill, explanation, source, worked examples and practice tasks.
- `propose()` stores the lesson as an unconfirmed working-memory record. It cannot be used for practice yet.
- `approve()` validates the stored lesson, requires an explicit caller action, confirms the memory record and consolidates it into long-term memory.
- `practice_view()` exposes prompts without answer keys; `grade_practice()` performs normalized exact-match grading.
- The lesson survives the existing memory serialization/checkpoint path.
- This is approved structured experience stored in memory, not semantic extraction from arbitrary dialogue and not neural-weight training. Semantic understanding remains unevaluated.

## Regression-gated fast-state adaptation (0.14.0)
- `Core/ozo_adaptive_lesson.py` connects an explicitly approved lesson to the existing `OzoCore.adapt_from_confirmed_memory()` gate.
- The caller supplies a regression probe that returns an answer for every held-out regression task. The evaluator compares exact-match answers before and after adaptation.
- If any previously correct answer is lost, both `fast_bias` and recurrent `state` are restored. Probe errors also restore the pre-experiment state.
- Accepted fast-state is persisted by the existing `OzoCore.save_checkpoint()` format; the checkpoint format and base parameters are unchanged.
- The current core has no natural-language response generator. The probe is an integration contract, not an implemented model-generation path. Exact-match is not semantic understanding.


## Autoregressive text generation (0.15.0)
- `Core/ozo_generation.py` adds greedy autoregressive decoding over the fixed 260-ID UTF-8 byte vocabulary.
- `OzoTextGenerator` feeds prompt bytes through OzoCore and repeatedly selects the highest-probability next byte token. Output is bounded by `max_new_tokens`; invalid/incomplete UTF-8 is replaced during display decoding.
- `OzoGenerationProbe` creates a response for every regression prompt using the core itself and does not read accepted-answer keys. It restores the recurrent state after each complete probe so evaluation does not leak state into adaptation.
- The adaptive lesson gate now rejects an experiment when the generated baseline has zero exact-match correct answers. A zero-score baseline cannot demonstrate retention of an already acquired skill.
- This is a generation mechanism, not evidence of language ability. The current random/untrained weights are not expected to produce meaningful Russian answers. There is no EOS token, semantic decoding, beam search, or learned Russian vocabulary.
- The generator requires `OzoCore.vocab_size == OzoTokenizer.vocab_size` (260). Base weights, tokenizer IDs, checkpoint format, and model architecture are unchanged.


## Guarded supervised training (0.16.0)
- `Core/ozo_training.py` adds `OzoTrainingSession`, a small supervised next-byte training loop around the existing `OzoCore.train_sequence()` BPTT implementation.
- Only `OzoLearningSet.training` prompts and targets are used for gradient updates. Exam answer keys are read only by the held-out evaluator; they are never passed to the training step or generation view.
- The session measures teacher-forced held-out exam loss before and after training. If the loss exceeds the baseline plus the caller's explicit tolerance, all base parameters are restored.
- Recurrent state and `fast_bias` are restored after the experiment. A successful run updates base parameters in memory only; no checkpoint is written automatically.
- `generate_exam()` returns generated responses for student-visible exam prompts without exposing answer keys.
- This stage is an algorithmic training-loop prototype, not a trained Russian model. The bundled dataset contains only four synthetic training examples; no meaningful language capability is claimed. Checkpoint persistence, independent corpus evaluation, and mobile measurements remain open.


## Training/exam/transfer experiment report (0.17.0)
- `Core/ozo_experiment.py` adds `OzoTrainingExperiment`, which trains only through the existing `OzoTrainingSession` and then generates answers for training, exam, transfer and regression prompts.
- Generation receives prompt text only. Training targets and exam/transfer answer keys are read only by grading code after generation.
- The report exposes exact-match scores, the training-minus-exam generalization gap, and regression changes before/after training.
- Recurrent state is restored after each generated split. Base parameters remain in memory only; no checkpoint is written.
- V2 datasets contain 8 training, 8 exam, 6 transfer and 4 regression examples. They are synthetic and intentionally use one-byte answer targets for a bounded next-byte probe.
- This is an experiment harness, not semantic evaluation or a capable Russian language model.
