# VAGEN

**VAGEN** is a multi-turn reinforcement learning framework for vision-language model (VLM)
agents, built on the [verl](https://github.com/volcengine/verl) 0.9 agent loop. Beyond task
success, it can reward the agent's world-model reasoning (state estimation and transition
modeling) with an LLM judge.

!!! note "Older versions"
    The previous full-featured release is documented at
    [VAGEN-Legacy](https://vagen.readthedocs.io/en/vagen-legacy/).

## Documentation

- [Quick Start](quickstart.md) - Installation and basic usage
- [Configuration](configuration.md) - Training configuration reference
- [Colocate Async](colocate-async.md) - Async scheduling, token-reward contract, and V0 fallback
- [Evaluation](evaluation.md) - Evaluate a checkpoint, and compare context policies
- [Custom Environment](custom-environment.md) - Build your own environment
- [Custom Filter](custom-filter.md) - Preprocess training data
- [Custom Metric](custom-metric.md) - Add W&B logging metrics
- [Known Issues](issues.md) - Model families and engine flags that need a workaround

## Links

- [Paper (arXiv)](https://arxiv.org/abs/2510.16907)
- [Project Website](https://vagen-ai.github.io/)
- [GitHub Repository](https://github.com/mll-lab-nu/VAGEN)
- [VAGEN-Legacy Branch](https://github.com/mll-lab-nu/VAGEN/tree/vagen-legacy)
