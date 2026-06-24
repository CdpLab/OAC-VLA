#  <p align="center">OAC-VLA: Ordinal Adaptive Chunking with Reinforcement Learning for Vision-Language-Action Models</p>

 <p align="center">Jia Liu, Jiaxu Ning, Zhou Zhuang, Zirui Jiang, and Dapeng Chen</p>
  <p align="center">Nanjing University of Information Science & Technology</p>

---
## <p align="center">ABSTRACT</p>
Vision-language-action models (VLA) are advancing rapidly in robotic manipulation, yet the discrete action representation underlying their action generation has long adopted a categorical parameterization, leaving its ordinal structure and uncertainty largely untapped. Meanwhile, action chunks are mostly executed at a fixed length, and existing adaptive attempts act only at inference time. We propose OAC-VLA, which uses an ordinal regression action head as a unified probabilistic foundation: it embeds the ordinal structure of actions into the probabilistic model and yields a zero-overhead uncertainty signal. Based on this signal, adaptive chunking decides the execution length within the same forward pass that produces the standard chunk prediction, and can thus be embedded into the high-frequency sampling loop of reinforcement learning. The proposed Online Trajectory Preference Optimization (OTPO) algorithm extends preference optimization to variable-length trajectories, using the Jensen-Shannon divergence between the action distributions of the success and failure groups to perform decision-point-level credit assignment without a separate reward model. Together, these components let training-time sampling and inference-time deployment run under the same adaptive execution rule. On CALVIN ABC$\rightarrow$D, OAC-VLA reaches  an average sequence length of 4.39 and a 5-step success rate of 75.5\%, with further validation on LIBERO. Ablations show that folding adaptive chunking into RL training yields markedly larger gains than applying it only at inference, confirming the critical role of training-inference execution consistency.

## Overview
we proposes OAC-VLA (Ordinal Adaptive Chunking VLA), whose pipeline is shown in the figure： We take the ordinal regression action head as a unified probabilistic foundation, and on top of it we build a monotonicity-based adaptive chunking mechanism together with an Online Trajectory Preference Optimization (OTPO) algorithm. This makes training-time trajectory sampling and inference-time deployment run under the same adaptive execution rule. 

<div align="center">
  <img src="./fig1.png" alt="An overview of the OAC-VLA pipeline" width="800"/>
</div>

## Results on Calvin ABC-D
| method | 1/5 | 2/5 | 3/5 | 4/5 | 5/5 | Avg. Len. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ord | 97.1 | 91.3 | 83.8 | 78 | 70.8 | 4.21 |
| Ord+ada | 96.9 | 90.8 | 84.8 | 79 | 72.9 | 4.24 |
| Ord+otpo | 97.5 | 92.6 | 85.6 | 79.5 | 72.5 | 4.28 |
| Ord+ada+otpo | 98.1 | 94.2 | 88.5 | 82.6 | 75.5 | 4.39 |

## 🛠️ Environment Setup

> OAC-VLA is built directly on top of the excellent work **[VLA-Adapter](https://github.com/OpenHelix-Team/VLA-Adapter)**, and our environment (including datasets and simulators) is **identical** to it. The steps below are self-contained; for extra GPU-specific training configs, please also refer to the VLA-Adapter repo.

### 1. Conda Environment
```bash
conda create -n oac-vla python=3.10.16 -y
conda activate oac-vla
```

### 2. Install Dependencies
```bash
# PyTorch (pick the command matching your CUDA: https://pytorch.org/get-started/locally/)
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0

# Clone OAC-VLA and install (this repo already contains the VLA-Adapter codebase)
git clone https://github.com/CdpLab/OAC-VLA.git
cd OAC-VLA
pip install -e .

# Build tools
pip install packaging ninja
ninja --version; echo $?   # should print 0

# Flash Attention 2 — see https://github.com/Dao-AILab/flash-attention/releases/tag/v2.5.5
pip install "flash-attn==2.5.5" --no-build-isolation
```

### 3. Benchmarks (LIBERO + CALVIN)
The datasets and simulators are the same as VLA-Adapter.

**LIBERO**
```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
pip install -e LIBERO
pip install -r experiments/robot/libero/libero_requirements.txt

# RLDS datasets (~10GB). NOTE: remove the "modified_" prefix from the folder names afterwards.
git clone git@hf.co:datasets/openvla/modified_libero_rlds
```

**CALVIN (ABC→D)**
```bash
git clone --recurse-submodules https://github.com/mees/calvin.git
export CALVIN_ROOT=$(pwd)/calvin
cd $CALVIN_ROOT && sh install.sh
cd $CALVIN_ROOT/dataset && sh download_data.sh ABC
```

> If you hit `AttributeError: 'NoneType' object has no attribute 'eglQueryString'`:
> ```bash
> sudo apt-get install libgl1-mesa-dev libegl1-mesa-dev libgles2-mesa-dev libglew-dev
> ```

### 4. VLM Backbone
Download the Prismatic-VLM (Qwen2.5-0.5B) backbone into `pretrained_models/`:
- https://huggingface.co/Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b

## Run

### 1. BC Training
Once the environment and dataset are set up, you can start fine-tuning the model using the following command. Please replace the placeholders (the parts enclosed in `< >`) with your actual paths and specify your GPU ID:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> python vla-scripts/finetune_dual_bc.py \
    --pretrained_checkpoint <YOUR_CHECKPOINT_PATH> \
    --expert_data_path <YOUR_DATA_PATH> \
    --task_suite calvin_abc \
    --train_mode discrete \
    --discrete_type ordinal \
    --num_bins 256 \
    --max_steps 200000 \
    --save_every 20000 \
    --train_proprio \
    --batch_size 16 \
    --learning_rate 2e-4 \
    --output_dir <YOUR_OUTPUT_DIR>
```

### 2. Reinforcement Learning Training
After completing the initial fine-tuning, the next step is online reinforcement learning. Make sure you have the fine-tuned BC model checkpoint ready, and replace the `<placeholders>` with your actual paths:
```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> python vla-scripts/online_grpo_calvin.py \
    --pretrained_checkpoint <YOUR_PRETRAINED_CHECKPOINT> \
    --bc_checkpoint <YOUR_BC_CHECKPOINT> \
    --output_dir <YOUR_OUTPUT_DIR> \
    --discrete_type ordinal --num_bins 256 \
    --max_steps 400 --num_generations 12 --ep_len 360 \
    --learning_rate 1e-5 \
    --temperature_initial 0.02 --temperature_final 0.005 --temperature_decay_steps 300 \
    --entropy_coef 0.001 \
    --use_otpo --otpo_beta 0.02 \
    --rollout_adaptive_chunk \
    --use_critical_weights \
    --critical_temporal_blend 0.0 \
    --save_every 20 --skip_no_count \
    2>&1 | tee logs/<YOUR_LOG_NAME>.log
```

### 3. Evaluation
After training is complete, you can evaluate the RL-finetuned model on the CALVIN benchmark using the following command. Please replace the placeholders with your corresponding checkpoint paths:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> python vla-scripts/evaluate_calvin_ord.py \
    --pretrained_checkpoint <YOUR_PRETRAINED_CHECKPOINT> \
    --rl_checkpoint <YOUR_RL_CHECKPOINT> \
    --use_discrete True \
    --discrete_type ordinal \
    --use_l1_regression True \
    --num_images_in_input 2 \
    --adaptive_chunk True \
    --adaptive_signal monotonicity \
    --adaptive_mode within \
    --adaptive_base_threshold 1.3 \
    --adaptive_cdp_modulation 0.0 \
    --use_fixed_rollout True \
    2>&1 | tee logs/<YOUR_LOG_NAME>.log
```

## ❤️ Acknowledgment

Our code is built upon [VLA-Adapter](https://github.com/OpenHelix-Team/VLA-Adapter). We sincerely thank the authors for open-sourcing their excellent work. We also thank [OpenVLA-OFT](https://github.com/moojink/openvla-oft), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), and [CALVIN](https://github.com/mees/calvin) for the foundations they provide.
