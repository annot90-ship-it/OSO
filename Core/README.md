# Ozo Core — experimental prototype 0.1

This directory contains the first executable neural-core experiment. It is a small recurrent neural network with a shared latent state and a next-token output head. It is intentionally inspectable and dependency-free.

## What it demonstrates
- recurrent state across an input sequence;
- next-token prediction;
- backpropagation through a short sequence for controlled offline toy training;
- bounded fast adaptation through a separate output-bias state;
- decay/reset of fast state;
- checkpoint save/restore.

## What it does not demonstrate
- useful Russian language competence;
- speech recognition or speech generation;
- multi-speaker separation;
- real-time learning safety at production scale;
- performance or memory fit on Redmi Note 8T;
- a final choice of RNN/SSM/Transformer architecture.

No external model, tokenizer, dataset, or pretrained weights are used. Tests use synthetic token sequences only. The future audio/image/video sensor interface remains a design requirement and is not implemented in this prototype.

Run: `python -m unittest discover -s Tests -v`.
