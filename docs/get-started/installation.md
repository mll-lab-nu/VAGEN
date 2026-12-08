# Installation

Set up a Conda environment with VAGEN, its pinned verl fork, and one rollout engine.

## Prerequisites

- Linux with NVIDIA GPUs (A100 80GB class for the examples) and a CUDA 13 driver.
- Python 3.12 exactly. The installer stops on any other version.
- Conda (recommended).

## Install

Pick one engine per environment. SGLang and vLLM pin different `flashinfer` builds and
cannot share an environment; create a second environment if you need both.

=== "SGLang"

    ```bash
    conda create -n vagen python=3.12 -y
    conda activate vagen
    git clone https://github.com/mll-lab-nu/VAGEN.git
    cd VAGEN
    bash scripts/install.sh
    ```

    Installs Torch 2.11.0, SGLang 0.5.13, and Transformers 5.8.1. Training scripts use
    SGLang by default.

=== "vLLM"

    ```bash
    conda create -n vagen-vllm python=3.12 -y
    conda activate vagen-vllm
    git clone https://github.com/mll-lab-nu/VAGEN.git
    cd VAGEN
    BACKEND=vllm bash scripts/install.sh
    ```

    Installs Torch 2.11.0, vLLM 0.22.0, and Transformers 5.8.1. Training scripts default to
    SGLang, so append `actor_rollout_ref.rollout.name=vllm` to select vLLM.

`scripts/install.sh` initializes the `verl` submodule (the VAGEN fork of verl 0.9, branch
`vagen-main`), installs VAGEN and verl in editable mode, and verifies the result. It is
safe to re-run. To reinstall VAGEN and verl without touching the engine, run
`SKIP_ENGINE=1 bash scripts/install.sh` (add `BACKEND=vllm` in a vLLM environment).

A good install ends with `Install verified.`. If it prints `Problems:` instead, fix each
package listed and re-run the installer. If the `causal-conv1d` build fails, see
[Troubleshooting](../reference/troubleshooting.md#causal-conv1d-build-fails).

Sokoban and FrozenLake need no extra setup. Navigation, PrimitiveSkill, and SpatialGym need
an environment server or a dataset download; see
[Built-in environments](../reference/environments.md).
