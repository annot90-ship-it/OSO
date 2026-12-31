# Weight Transfer Lab

Purpose: inspect external checkpoints without loading or modifying them by default. Record exact upstream revision, architecture, tokenizer, tensor format, quantization, license, SHA-256, and resource requirements.

Transfer paths: verified distillation across architectures; adapters only where architecture and interfaces are compatible; direct merging only with demonstrated compatibility. Default mode is inspection/dry-run. No checkpoint download, conversion, training, or weight write is performed by CI.
