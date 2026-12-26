# RLSF: Fine-Tuning LLMs via Symbolic Feedback复现与机制分析代码库

本仓库是ECAI 2025论文RLSF: Fine-Tuning LLMs via Symbolic Feedback的完整复现与机制消融分析代码库。传统基于序列级标量奖励的强化学习微调难以在长序列生成中精确定位局部语法或领域规则错误。RLSF调用编译器、化学信息学工具与计算机代数系统等外部不可微符号推理器生成错误诊断证明。分词器字符偏移映射将该诊断证明转换为BPE子词级稠密奖励向量，并结合广义优势估计驱动近端策略优化更新。

本代码库完整实现了伪代码转C++程序合成、LlaSMol三大化学分子与反应预测以及Game of 24算术思维树推理三大论文任务。代码库进一步提供了BPE子词多数字符归属消融、词元奖励数值区间消融与异步进程池并发编译加速测试。此外代码库还包含跨语言Python代码合成迁移实验以及训练期微调与推理期多步符号过滤协同分析。

## 实验平台与软硬件环境

全部微调与评测实验在一台运行Ubuntu Linux操作系统的服务器上完成。该服务器配备两颗Intel Xeon Silver 4210R处理器共40个逻辑核心、247.31GB内存以及两块单卡显存24GB的NVIDIA GeForce RTX 3090显卡。实验环境的核心软硬件版本如下表所示。

| 环境类别 | 组件名称 | 版本与规格 |
| --- | --- | --- |
| 操作系统 | Ubuntu Linux | Linux x86_64, glibc 2.43 |
| 中央处理器 | Intel Xeon Silver 4210R | 2.40GHz, 40逻辑核心 |
| 系统内存 | DDR4 ECC RAM | 247.31GB |
| 图形处理器 | NVIDIA GeForce RTX 3090 | 2块，单卡显存24GB，驱动595.112.07 |
| 编程语言与深度学习框架 | Python / PyTorch / CUDA | Python 3.11.18, PyTorch 2.8.0, CUDA 12.8 |
| 微调与量化依赖库 | Transformers / TRL / PEFT / bitsandbytes | 4.55.2 / 0.22.2 / 0.17.0 / 0.51.0 |
| 外部符号验证工具 | g++ / RDKit / SymPy | g++ 15.2.0 / RDKit 2026.9.3 / SymPy 1.14.0 |

执行以下命令可克隆仓库并完成Python依赖环境安装。

```bash
git clone https://github.com/LichiY/RLSF-Reproduction.git
cd RLSF-Reproduction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 仓库目录与文件职责

仓库按基础算法库、数据集构建脚本、领域实验入口与实验结果汇总四层结构组织，各目录及核心文件的具体职责如下表所示。

| 相对路径 | 模块职责说明 |
| --- | --- |
| `src/symbolic_reasoners.py` | 实现Game of 24的SymPy有理数与多重集检查器、化学任务的RDKit语法与化合价检查器、C++异步并发编译测试沙箱、Python语法树与断言执行器及字符到BPE子词投影函数 |
| `src/rlsf_trainer.py` | 实现仅在响应区间计算交叉熵的有监督微调模块、支持bfloat16与4bit NF4量化的基座模型加载器、冻结参考策略与线性价值头封装以及兼容标量奖励与词元向量奖励的PPO训练器 |
| `src/game24_tot.py` | 实现Game of 24的五样本直接提示IO、链式思维提示CoT、思维树ToT广度优先搜索评测器以及分步提议训练样本构造器 |
| `src/runtime_guard.py` | 实现单卡设备隔离检查、单进程显存比例上限控制、临时沙箱目录初始化与全局随机种子固定 |
| `src/download_models.py` | 下载实验所需的开源预训练基座模型权重快照并生成`./experiments/model_manifest.json`清单 |
| `src/env_probe.py` | 校验核心Python依赖包版本并执行SymPy、RDKit与g++基础可用性与延迟快速探测 |
| `src/verify_environment.py` | 全面核验软硬件环境、预训练模型高速分词器、g++在C++17与O2参数下的SPoC编译执行闭环、七套数据集无泄漏统计与Python源码规范，输出`./results/environment_and_datasets.json` |
| `src/test_reasoners_and_ppo.py` | 执行四大符号推理器词元奖励对齐断言以及SFT适配器合并加单步稠密PPO梯度更新的端到端单元测试 |
| `experiments/code_eval_utils.py` | 封装代码合成实验的动态词元上限解码、Popen异步进程池编译沙箱、四类编译运行错误分类器与末层自注意力权重提取工具 |
| `experiments/run_spoc_deepseek.py` | 在`deepseek-ai/deepseek-coder-1.3b-base`上执行SPoC全量1,778条TESTP测试样本共158道未见题目的五种配置微调与评测，输出`./results/spoc_deepseek_results.json` |
| `experiments/run_spoc_codegemma.py` | 在`google/codegemma-2b`上执行SPoC全量1,778条TESTP测试样本的跨模型微调与评测，输出`./results/spoc_codegemma_results.json` |
| `experiments/run_python_and_parallel_bench.py` | 实测g++五档并发批大小Popen加速比，并在MBPP 257题与HumanEval 164题上执行跨语言迁移与三种词元奖励区间消融，输出`./results/python_and_latency_results.json` |
| `experiments/extract_code_diagnostics.py` | 统计SPoC全量测试集四类互斥错误分布，提取真实伪代码转C++对比案例及词元奖励、优势值与末层注意力轨迹，输出`./results/code_diagnostics.json`与`./results/code_summary.json` |
| `experiments/math_chem_utils.py` | 封装算术与化学实验的4bit QLoRA训练器、长度归一化词元奖励缩放、适配器合并采样与末层自注意力捕获模块 |
| `experiments/run_game24.py` | 在`google/gemma-2b-it`与`mistralai/Mistral-7B-v0.1`上执行Game of 24标准测试集与高难分布外测试集评测、BPE子词归属消融及推理期多步符号过滤协同实验，输出`./results/game24_results.json`与`./results/tot_symbolic_filtering_results.json` |
| `experiments/run_llasmol_chemistry.py` | 在`facebook/galactica-1.3b`上执行LlaSMol分子生成MG、正向合成FS与逆合成RS微调评测、生成长度规律分析与千次符号调用延迟基准，输出`./results/llasmol_chemistry_results.json` |
| `experiments/extract_math_chem_diagnostics.py` | 汇总化学与24点细粒度错误分类表，提取配对思维树搜索分支节点与词元级注意力对齐轨迹，输出`./results/math_chem_diagnostics.json` |
| `experiments/run_all_math_chem.py` | 算术与化学实验串联主控入口，按顺序自动完成Game of 24、LlaSMol三任务及错误与轨迹诊断全部流程 |
| `data/scripts/` | 存放公开原始数据集下载、SPoC去重构建、LlaSMol防泄漏多解拆分、Game of 24与Python拓展集构建及SHA-256清单校验脚本 |
| `docs/dataset_and_trl_notes.md` | 说明原始数据集附录过滤规则、防泄漏拆分统计与词元级稠密奖励PPO张量对齐实现细节 |
| `results/` | 归档环境核验结果与三大领域全部实验产出的10份结构化指标与诊断JSON文件 |

## 数据集构建与环境核验命令

执行以下命令可从公开学术数据源下载并构建全部七套无泄漏数据集，下载预训练模型权重至`./models`，并运行环境完整性核验与符号推理器单元测试。

```bash
export TMPDIR=./tmp
mkdir -p ./tmp ./models ./results

# 下载并构建SPoC、LlaSMol、Game of 24及MBPP与HumanEval数据集
python data/scripts/download_raw_datasets.py
python data/scripts/build_game24_ext.py
python data/scripts/build_spoc.py
python data/scripts/build_llasmol.py
python data/scripts/verify_all_data_and_scripts.py

# 按需缓存开源预训练基座模型至本地models目录
python src/download_models.py --cache-dir ./models/.hf_cache/hub --manifest ./experiments/model_manifest.json \
  --models unsloth/gemma-2b-it mistralai/Mistral-7B-v0.1 facebook/galactica-1.3b deepseek-ai/deepseek-coder-1.3b-base google/codegemma-2b

# 运行环境、数据集与代码规范全量核验及PPO单元测试
CUDA_VISIBLE_DEVICES=0 python src/verify_environment.py --root . --models-dir ./models --tmpdir ./tmp --output ./results/environment_and_datasets.json
CUDA_VISIBLE_DEVICES=0 python src/test_reasoners_and_ppo.py
```

## 三大领域实验运行命令

以下全部实验脚本均基于项目根目录相对路径运行。在配备两块NVIDIA GeForce RTX 3090显卡的平台上，可通过`CUDA_VISIBLE_DEVICES=0`与`CUDA_VISIBLE_DEVICES=1`分别在两块显卡上并行运行程序合成实验与算术化学实验。

### 程序合成领域实验

程序合成领域包含SPoC伪代码转C++双基座模型全量1,778条TESTP测试集评测与异步进程池并发编译加速测试。该部分脚本同时执行MBPP与HumanEval跨语言迁移、词元奖励区间消融以及编译运行错误分类与词元注意力轨迹提取。

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/run_spoc_deepseek.py --root . --tmp-root ./tmp
CUDA_VISIBLE_DEVICES=0 python experiments/run_spoc_codegemma.py --root . --tmp-root ./tmp
CUDA_VISIBLE_DEVICES=0 python experiments/run_python_and_parallel_bench.py --root . --tmp-root ./tmp
CUDA_VISIBLE_DEVICES=0 python experiments/extract_code_diagnostics.py --root . --tmp-root ./tmp
```

### 化学分子与反应领域实验

化学领域在`facebook/galactica-1.3b`上完成LlaSMol分子生成MG、正向合成FS与逆合成RS三项任务的无泄漏微调与评测，同时量化标量奖励引发的SMILES长度缩短现象并测算RDKit与SymPy千次调用延迟。

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=./src python experiments/run_llasmol_chemistry.py --root . --env-json ./results/environment_and_datasets.json --tmpdir ./tmp
```

### 算术符号推理与综合诊断实验

算术推理领域在`google/gemma-2b-it`与`mistralai/Mistral-7B-v0.1`上完成Game of 24第901至1000局标准测试集与第1001至1100局高难分布外测试集评测。该组实验验证了BPE子词多数字符归属机制以及训练期RLSF与推理期多步符号过滤的协同效果。后续诊断脚本统一提取化学与算术任务的细粒度错误分布、思维树搜索轨迹与词元注意力热力图数据。

```bash
# 分步执行24点算术推理实验与跨任务错误及轨迹诊断
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=./src python experiments/run_game24.py --root . --env-json ./results/environment_and_datasets.json --tmpdir ./tmp
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=./src python experiments/extract_math_chem_diagnostics.py --root . --tmpdir ./tmp

# 或通过串联主控脚本一键运行算术与化学全部实验
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=./src python experiments/run_all_math_chem.py --root . --env-json ./results/environment_and_datasets.json --tmpdir ./tmp --stage all
```

## 参考文献

Piyush Jha, Prithwish Jana, Pranavkrishna Suresh, Arnav Arora, and Vijay Ganesh. RLSF: Fine-Tuning LLMs via Symbolic Feedback. In Proceedings of the 28th European Conference on Artificial Intelligence, ECAI 2025.
