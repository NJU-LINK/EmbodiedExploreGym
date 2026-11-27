# EmbodiedExploreGym

> EmbodiedExploreGym: Completing Embodied Tasks through Exploration, Interaction, and Memory

NJU-LINK · Alibaba AMAP

[Project Page](https://nju-link.github.io/EmbodiedExploreGym.github.io) · [Benchmark](https://huggingface.co/datasets/NJU-LINK/EmbodiedExploreBench) · [Evaluation](#evaluate-your-model)

**EmbodiedExploreBench** evaluates whether embodied agents can explore, acquire information, and complete tasks across multiple stages. It is built in **EmbodiedExploreGym**, an interactive 3D environment that connects first-person observations, navigation, and NPC interaction through a unified tool interface.

We release:

- **307 tasks across 11 scenes**, covering 12 task types and five evaluation categories.
- Task configurations, environment annotations, and subtask scoring definitions.
- Gym runtime, model evaluation scripts, and judges for task success and subtask completion.

[![EmbodiedExploreGym](docs/assets/readme/overview.gif)](https://nju-link.github.io/EmbodiedExploreGym.github.io)

## What We Study

Task execution depends on information acquired along the way. Agents explore unfamiliar locations, obtain clues from observations and NPC dialogue, and retain these clues for later decisions. Conditional requirements and revised instructions connect different stages of a task. The Gym handles spatial computation and path execution, allowing evaluation to focus on planning and sustained task completion.

![EmbodiedExploreGym tool interface and an example task connecting exploration, inspection, and reporting](docs/assets/readme/gym-overview.png)

## Benchmark in Brief

The benchmark spans indoor and outdoor scenes, with five categories: **Visual Search and Selection**, **Spatial Action and Route Execution**, **Information Gathering and Communication**, **Instruction Reasoning and Adaptation**, and **Memory and State Tracking**.

Scene annotations and visual evidence guide task construction. Ground truth verification, solvability review, and difficulty review refine 839 candidates into 307 tasks. Each task contains 2 to 11 annotated subtasks.

![Task categories, validation stages, scene coverage, and subtask distribution in EmbodiedExploreBench](docs/assets/readme/benchmark-statistics.png)

## Main Results

Results on all 307 tasks with 480 × 360 RGB observations and a budget of 100 decision rounds. SR measures task success rate, and SCR measures the mean fraction of completed subtasks per task.

| Model | SR (%) ↑ | SCR (%) ↑ |
| :--- | ---: | ---: |
| Gemini-4-Argon | **67.43** | **78.91** |
| GPT-6.1-Sol | 63.52 | 74.10 |
| Claude-Opus-5.5 | 62.21 | 76.76 |
| GPT-6-Astra | 60.26 | 70.26 |
| Claude-Sonnet-5.5 | 58.31 | 75.09 |
| GPT-6-Sol | 52.77 | 69.55 |
| Qwen3.8-Max | 52.77 | 67.01 |
| Gemini-3.8-Flash | 51.47 | 67.18 |
| GPT-5.6-Sol | 48.21 | 66.32 |
| Kimi-K3 | 43.00 | 60.24 |
| DeepSeek-V4.1-Flash | 42.35 | 61.19 |
| GPT-6-Luna | 14.01 | 37.55 |

## Installation

Live evaluation runs on **Linux with an NVIDIA GPU**, a working Vulkan driver, and Python 3.10. The experiments used Python 3.10.21; runtime dependencies are pinned to the server environment. Use the prebuilt **UnrealZoo UE5.7 Linux** scene package; an Unreal Editor installation is not required.

From the repository root:

```bash
sudo apt-get install -y bubblewrap libvulkan1 vulkan-tools libgl1
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[runtime]"
eeb-check
```

For scoring existing trajectories only, install with `python -m pip install -e .`.

### UnrealZoo scenes

Download the UE5.7 package from [ModelScope](https://modelscope.cn/datasets/UnrealZoo/UnrealZoo-UE5/files) or [Hugging Face](https://huggingface.co/datasets/UnrealZoo/UnrealZoo_UE5), then extract it and set:

```bash
export UnrealEnv=/path/to/UnrealZoo_UE5_7_Linux_v1.0.0
test -x "$UnrealEnv/UnrealZoo_UE5_7/Binaries/Linux/UnrealZoo_UE5_7"
nvidia-smi
vulkaninfo --summary
```

`UnrealEnv` points to the directory containing `UnrealZoo_UE5_7/`. The runner loads the scene, initial position, NPCs, and semantic points from each task. It starts and stops UE automatically. See the [UnrealZoo installation guide](https://github.com/UnrealZoo/unrealzoo-gym#-quick-start) for scene package details.

### SAM2 visual approach

Use a separate environment for SAM2, matching the experiment setup (PyTorch 2.5.1, TorchVision 0.20.1, CUDA 12.1). See the [SAM2 installation guide](https://github.com/facebookresearch/sam2#installation) for GPU setup.

```bash
python3.10 -m venv .venv-sam2
.venv-sam2/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
git clone https://github.com/facebookresearch/sam2.git .dependencies/sam2
.venv-sam2/bin/python -m pip install -e .dependencies/sam2 numpy==2.2.6 pillow==12.3.0
mkdir -p checkpoints
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt \
  -o checkpoints/sam2.1_hiera_large.pt
```

Start the segmentation service in a separate terminal from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0 .venv-sam2/bin/python sam3/tools/sam2_tool_service.py \
  --port 7862 --device cuda \
  --checkpoint checkpoints/sam2.1_hiera_large.pt \
  --model-config configs/sam2.1/sam2.1_hiera_l.yaml
```

Verify it with `curl --noproxy '*' http://127.0.0.1:7862/health`. Depth comes from the simulator; no depth prediction model is required.

## Evaluate Your Model

Copy the configuration template:

```bash
cp .env.example .env
```

Set the model and judge configuration in `.env`.

The model endpoint must accept image inputs and function calls. A locally hosted model can use the same interface. Each decision receives the current RGB image, task instructions, conversation history, and tool feedback. The baseline uses the selected model directly for visual reasoning. Release prompts and tool feedback are in English.

### Run trajectories

Check task selection and runtime files without launching UE or calling model APIs:

```bash
eeb-run --env-file .env --output outputs/my-model --gpu-id 0 --dry-run
```

Start with one task:

```bash
eeb-run --env-file .env --output outputs/my-model --gpu-id 0 \
  --task-id 001_command_center_comparative_selection
```

Then run all 307 tasks in the same output directory:

```bash
eeb-run --env-file .env --output outputs/my-model --gpu-id 0 --resume
```

The default is **480 × 360 RGB and 100 decision rounds per task**, with SAM2 visual approach enabled. The agent receives the semantic points specified in `agent_input`. Known-point `go_to` uses teleportation by default; local movement uses NavMesh. Task-specific navigation and interaction settings are applied automatically. Model output budgets should be set explicitly for the endpoint being evaluated.

`--resume` keeps completed episodes, including task failures, and retries execution errors or missing episodes. Use a new output directory when changing the model or experimental settings. API keys can be updated in `.env` before resuming.

For parallel evaluation, run one process per worker with distinct `--port`, output directory, and SAM2 endpoint. Split the task list with `--num-shards N --shard-index I`, where `I` starts at zero. Each worker receives a separate UE configuration and temporary directory. `--gpu-id` selects the UE/Vulkan adapter; confirm its mapping with `vulkaninfo`, since it can differ from CUDA device numbering.

### Score trajectories

Once trajectories are available, run the judge:

```bash
eeb-evaluate \
  --episodes outputs/my-model/episodes \
  --env-file .env \
  --output outputs/my-model/evaluation.json \
  --resume

eeb-aggregate \
  --scores outputs/my-model/evaluation.json \
  --output outputs/my-model/summary.json
```

For a single-task test, also pass its `--task-id` to `eeb-evaluate`. For multiple workers, pass their common parent directory as `--episodes`.

**Success Rate (SR)** measures whole-task success. **Subtask Completion Rate (SCR)** averages each task's fraction of completed subtasks. Spatial and interaction conditions use recorded execution evidence; semantic judges assess reported content. The CLI option and JSON field for SCR are named `gcs`.

Judge errors remain unscored. Repeat the scoring command with `--resume` to retry them without running UE again. Use `--mode sr`, `--mode gcs`, or `--mode both` to select metrics.

Episodes are saved under `outputs/my-model/episodes/<task_id>/<attempt>/`:

| File | Contents |
| --- | --- |
| `task.json` | Task snapshot used for this episode |
| `result.json` | Final answer, tool events, and execution status |
| `trajectory.jsonl` | Recorded positions and environment state |
| `step_images/` | Visual records of decisions and actions |
| `runner.log`, `server.log` | Execution and environment logs |

`result.json` records execution; judged task success is in `evaluation.json`. Use `eeb-data --scene hospital --task-type deliver_report` to inspect a task subset, and `--help` on each command for additional options.

## Project Structure

```text
EmbodiedExploreGym/
├── data/                        Task definitions and manifest
├── subtasks/                    Subtask scoring definitions
├── envs/                        Semantic points and door configurations
├── src/embodied_explore_bench/
│   ├── run.py                   Model evaluation and resumption
│   ├── data.py                  Dataset loading and inspection
│   └── evaluation/              Judges, scoring rules, and aggregation
├── gym_unrealcv/                UnrealZoo environment integration
├── tools/scene_recorder/         UE server, tools, and model agent
├── tools/visualize/              Episode launcher and trajectory capture
├── sam3/tools/                  SAM2 service and visual approach
├── docs/
│   ├── index.html               Project page
│   └── assets/                  Paper, figures, and demonstrations
├── tests/                       Dataset and aggregation checks
├── pyproject.toml               Installation and command entry points
└── .env.example                 Model and judge configuration template
```

Task documents include agent input, environment setup, and evaluation criteria. The `agent_input` field contains the initial information exposed to the agent. Subtask definitions are used by the evaluator.

Run checks with `python -m unittest discover -s tests`. Preview the project page with `python -m http.server 8000 --directory docs`.

The environment integration adapts [UnrealZoo](https://github.com/UnrealZoo/unrealzoo-gym); its upstream license is included in [gym_unrealcv/LICENSE](gym_unrealcv/LICENSE). SAM2 and the UE scene package are installed separately.

## Citation

```bibtex
@misc{ji2026embodiedexploregym,
  title={EmbodiedExploreGym: Completing Embodied Tasks through Exploration, Interaction, and Memory},
  author={Yiyan Ji and Ziteng Feng and Jiayi Tian and Qianqian Xie
          and Jingbo Wang and Jiaming Wang and Hang Zhang and Fei Wang
          and Yuting Xu and Tianlin Zhang and Xu Hu and Xiuxian Li
          and Wei Zhang and Mingyang Yin and Jia Lu and Junran Peng
          and Zhaoxiang Zhang and Mu Xu and Jiaheng Liu},
  year={2026}
}
```
