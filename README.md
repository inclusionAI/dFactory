<div align="center">
  <img src="https://mdn.alipayobjects.com/huamei_qa8qxu/afts/img/A*9yAZT61NXRkAAAAARBAAAAgAemJ7AQ/original" width="40%" alt="dFactory" />
</div>

# dFactory

dFactory trains discrete diffusion language models with PyTorch FSDP2 and
VeOmni. Fine-tune LLaDA2 on conversations, continue pretraining on tokenized
documents, or train a Qwen3 model with SolDiff and generate text from its
Hugging Face export.

[Training recipes](#training-recipes) · [LLaDA2 quickstart](#llada2-quickstart) ·
[SolDiff training and generation](#soldiff-training-and-generation) ·
[Migration guide](docs/source/start/migration.rst) · [Changelog](CHANGELOG.md)

> **`develop` is the default branch.** Work on dFactory 0.2 is ongoing.
> Create feature branches from `develop` and open pull requests against it.
>
> **Coming from `main`?** The earlier layout used a VeOmni submodule and
> `tasks/` scripts. Install the standalone package from the repository root
> and move your settings to [recipe YAML](docs/source/start/configs.rst).
> Follow the [migration guide](docs/source/start/migration.rst) to import
> old weights and start a new run with fresh optimizer and scheduler state.

## Training recipes

Select a YAML file by model and training objective. The input column shows
the JSONL field expected by each profile.

| Recipe | Model and configuration | Input |
| --- | --- | --- |
| [Block diffusion SFT](docs/source/algo/block_diffusion.rst) | [LLaDA2 Mini](configs/recipes/sft/llada2_mini.yaml) · [Mini with sliding-window attention](configs/recipes/sft/llada2_mini_swa.yaml) · [Flash](configs/recipes/sft/llada2_flash.yaml) | `messages` |
| [Autoregressive SFT](docs/source/algo/ar_sft.rst) | [LLaDA2 Mini](configs/recipes/ar_sft/llada2_mini.yaml) | `messages` |
| [MTF](docs/source/algo/mtf.rst) | [LLaDA2 Mini](configs/recipes/mtf/llada2_mini.yaml) | `messages` |
| [EMTF](docs/source/algo/emtf.rst) | [LLaDA2 Mini](configs/recipes/emtf/llada2_mini.yaml) | `messages` |
| [EMTF random-T2T](docs/source/algo/emtf_random_t2t.rst) | [LLaDA2 Mini](configs/recipes/emtf_random_t2t/llada2_mini.yaml) | `messages` |
| [AR2BD](docs/source/algo/ar2bd.rst) | [LLaDA2 Mini](configs/recipes/ar2bd/llada2_mini.yaml) | `input_ids` |
| [ESTF](docs/source/algo/estf.rst) | [LLaDA2 Mini](configs/recipes/estf/llada2_mini.yaml) | `input_ids` |
| [SolDiff](docs/source/algo/soldiff.rst) | [Qwen3 1.7B](configs/recipes/soldiff/qwen3_1.7b.yaml) · [Qwen3 8B](configs/recipes/soldiff/qwen3_8b.yaml) | `input_ids` |

## Installation

Training requires x86-64 Linux, Python 3.11–3.13, NVIDIA GPUs, CUDA 12.8
and NCCL. Use at least two GPUs per node with enough aggregate memory for
the model, gradients and optimizer state. The single-node training examples
use eight GPUs.

Clone the default branch. Run the remaining commands from the repository root.

```bash
git clone https://github.com/inclusionAI/dFactory.git
cd dFactory
```

Install with uv. VeOmni is a package dependency.

```bash
uv sync --locked
source .venv/bin/activate
```

<details>
<summary>Alternative installation with pip</summary>

Install Torch first so the FlashAttention build can import it.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging ninja
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
  --no-build-isolation -e .
```

</details>

Check the installation and inspect a profile before downloading weights.

```bash
dfactory recipes list
dfactory models list
dfactory datasets list
dfactory recipes describe sft
dfactory config validate --config configs/recipes/sft/llada2_mini.yaml
```

Validation checks the configuration and prints the resolved YAML. A valid
configuration can still contain placeholder paths. Check that the model,
tokenizer and data files are accessible before starting a job.

## LLaDA2 quickstart

### Prepare the weights

Download the original model and merge its experts for training. Keep the
original directory for the tokenizer. Run the following blocks in the same
Bash session.

```bash
ASSETS="$HOME/dfactory-assets"
mkdir -p "$ASSETS"
python scripts/download_hf_model.py \
  --repo-id inclusionAI/LLaDA2.0-mini-preview \
  --local-dir "$ASSETS/llada2-mini"

python scripts/moe_convertor.py \
  --input-path "$ASSETS/llada2-mini" \
  --output-path "$ASSETS/llada2-mini-merged" \
  --mode merge
```

### Prepare conversation data

The SFT profile reads one conversation per JSONL line.

```json
{"messages":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"4"}]}
```

For a first run, the [GSM8K helper](scripts/build_gsm8k_dataset.py) downloads
the dataset and writes `gsm8k_datasets/gsm8k_train.jsonl` and
`gsm8k_datasets/gsm8k_test.jsonl`. Skip this step if you have your own JSONL.

```bash
python scripts/build_gsm8k_dataset.py
```

### Launch SFT

Use the training split below or replace `data.path` with your own file.

```bash
NPROC_PER_NODE=8 bash scripts/train_single_node.sh \
  configs/recipes/sft/llada2_mini.yaml \
  --set model.weights_path="$ASSETS/llada2-mini-merged" \
  --set model.tokenizer_path="$ASSETS/llada2-mini" \
  --set data.path=gsm8k_datasets/gsm8k_train.jsonl \
  --set run.output_dir=outputs/llada2-mini-sft
```

## SolDiff training and generation

Start with Qwen3 weights matching the selected profile. Skip the LLaDA2
expert conversion. Supply unpadded token IDs from the matching tokenizer,
one document per JSONL line.

```json
{"input_ids":[100,200,151645]}
```

The loader concatenates documents and drops the last incomplete row.
Provide enough data for full 4,096-token rows and the configured batch.
Keep `data.format=token_records` and `data.packing=false`.

Replace the two input paths below. Enable Hugging Face export explicitly
to generate text after training.

```bash
NPROC_PER_NODE=8 bash scripts/train_single_node.sh \
  configs/recipes/soldiff/qwen3_1.7b.yaml \
  --set model.weights_path=/path/to/qwen3-1.7b \
  --set data.path=/path/to/token-documents.jsonl \
  --set run.output_dir=outputs/soldiff \
  --set checkpoint.save_hf_weights=true
```

Replace `N` with the final optimizer step. For an existing SolDiff export
with a trained prior head, point `--model-path` directly to that directory.

```bash
python scripts/soldiff/generate.py \
  --model-path outputs/soldiff/checkpoints/global_step_N/hf_ckpt \
  --prompt "The capital of France is" \
  --max-new-tokens 64
```

The [SolDiff guide](docs/source/algo/soldiff.rst) covers published models,
the 8B profile, decoding strategies and standalone Transformers generation.

## Distributed training and checkpoints

The [single-node launcher](scripts/train_single_node.sh) sets `distributed.dp`,
validates the resolved configuration and starts `torchrun --standalone`.
Omit `NPROC_PER_NODE` to use every visible GPU. Use `CUDA_VISIBLE_DEVICES`
to select devices. For each profile, `optimization.global_batch_size` must
be divisible by `optimization.micro_batch_size × distributed.dp`.

For [multi-node training](docs/source/advanced/distributed.rst), set
`distributed.dp` to the total process count across all nodes. Use shared
paths for weights, tokenizer, training data and output.

<details>
<summary>Multi-node LLaDA2 Mini SFT with torchrun</summary>

Copy the [SFT profile](configs/recipes/sft/llada2_mini.yaml) to shared storage,
replace the input and output paths, and set `CONFIG` to the edited file.
Set `NNODES`, `NPROC_PER_NODE`, `MASTER_ADDR` and `MASTER_PORT` on all nodes.
Run this command once per node with a distinct `NODE_RANK` starting at zero.

```bash
WORLD_SIZE=$((NNODES * NPROC_PER_NODE))
torchrun --nnodes="$NNODES" --node-rank="$NODE_RANK" \
  --nproc-per-node="$NPROC_PER_NODE" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m dfactory train --config "$CONFIG" \
  --set distributed.dp="$WORLD_SIZE" \
  --set optimization.global_batch_size="$WORLD_SIZE"
```

</details>

Each run writes `resolved.yaml` under `run.output_dir`. To resume, append
`--set checkpoint.resume_from=/path/to/checkpoints/global_step_N` to your
launch command. Keep the entire step directory, including model assets and
any auxiliary model state. The `hf_ckpt` export is for inference and lacks
the optimizer, scheduler and data-loader state needed to resume training.

## Architecture and extensions

The [architecture guide](docs/source/architecture.rst) describes how dFactory
separates training logic from the VeOmni runtime. A [recipe](docs/source/extend/recipes.rst)
defines its configuration, validation, data preparation and trainer.
`BaseTrainer` manages distributed execution, optimization, checkpoints and
exports. Recipes such as SolDiff can also register auxiliary models.

Use the [Python API](docs/source/extend/api.rst) or register a plugin
through Python entry points.

```toml
[project.entry-points."dfactory.recipes"]
my_recipe = "my_package.recipe:recipe_spec"

[project.entry-points."dfactory.datasets"]
my_source = "my_package.data:dataset_spec"

[project.entry-points."dfactory.models"]
my_model = "my_package.model:model_spec"
```

See the [plugin guide](docs/source/extend/plugins.rst) and the
[installable examples](examples/plugins) for all three interfaces.

## Contributing

Start from an up-to-date `develop` branch and open your pull request against
`develop`. Run these checks on a supported multi-GPU CUDA host.

```bash
uv sync --locked --extra dev --extra docs
uv run ruff format --check .
uv run ruff check .
uv run pytest -q
uv run sphinx-build -W --keep-going -b html docs/source docs/_build/html
uv build
```

For release qualification, follow the [release checklist](docs/source/contributing/releasing.rst)
for clean wheel installation, single-node and multi-node training, and checkpoint recovery.

## License

[Apache License 2.0](LICENSE)
