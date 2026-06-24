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
