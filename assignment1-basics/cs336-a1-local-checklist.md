# CS336 本地计划（定稿版）

跳过 Assignment 2（CUDA/Triton/多卡），本地 MacBook Pro M4 Max 上做 A1/A3/A4/A5，不用云 GPU。总动手约 135 小时，日历约 4 周（含 12 月 28 日–1 月 1 日旅行缓冲，避开 12 月 31 日 CZ659），机器时间并行挂后台/过夜。1 月 3 日不是硬 deadline，滑期时先砍「可砍」、再砍「重要」，「必保」不动。

## 工时分配与优先级

| 作业 | 小时 | 必保 | 重要（时间够就做） | 可砍 |
|---|---|---|---|---|
| A1 Basics | 40 | BPE 高效实现、Transformer、TinyStories 训练到 val loss ~1.8、生成样例 | 学习率扫描、4 个 ablation（40M tokens/个）、OWT 缩小版主实验（过夜跑） | leaderboard、batch size 穷举 |
| A3 Scaling | 12 | IsoFLOP 拟合 + 外推 + 结论 | 本地 3–5 个小 run 验证预测 | 大规模自跑 scaling 网格 |
| A4 Data | 38 | 端到端流水线（转文本/语言/质量/PII 过滤）、MinHash 去重、处理后数据 vs baseline 训练对比 | 质量分类器、1–2 组数据混合对比 | 全量 Common Crawl、leaderboard |
| A5 Alignment/RL | 45 | SFT + 评测、GRPO 实现且奖励曲线学得动、base/SFT/GRPO 三方对比 | 方差削减与 clip 消融、DPO 小规模 | safety 可选部分、大规模评测集 |
| 合计 | 约 135 | | | |

## 日期表（约 35 小时/周活跃周）

| 日期 | 内容 |
|---|---|
| 12 月 14–15 日 | A1 BPE + tokenizer 测试（训练挂后台） |
| 12 月 16–17 日 | A1 Transformer 组件 |
| 12 月 18 日 | A1 loss/AdamW/数据加载/checkpoint，overfit 验证 |
| 12 月 19–20 日 | A1 正式训练 + 学习率扫描 + ablation（后台连跑） |
| 12 月 21 日 | A1 OWT 缩小版过夜 run + 实验日志收尾 |
| 12 月 22–23 日 | A3 IsoFLOP 拟合、外推、本地验证 run |
| 12 月 24–26 日 | A4 流水线：转文本、语言识别、过滤（子集后台处理） |
| 12 月 27 日 | A4 去重 + 分类器 + 数据混合；顺带 EVUS/选座核查 |
| 12 月 28 日–1 月 1 日 | 旅行缓冲：家人、行李、12 月 31 日 CZ659、落地安顿；只挂后台 run，不排新内容 |
| 1 月 2 日 | A4 最终训练对比 + 日志收尾（或提前到 12 月 27 日过夜跑完） |
| 1 月 3 日 | A5 SFT + 评测子集 |
| 1 月 4–5 日 | A5 GRPO 实现 + 单元验证 |
| 1 月 6 日 | A5 GRPO 小跑 debug（熔断线：不学就降规模） |
| 1 月 7–9 日 | A5 正式 GRPO run + 消融 + 三方评测 |
| 1 月 10 日 | DPO 小规模（可选）或补实验 |
| 1 月 11–12 日 | 四个作业日志、README、仓库收尾、push |

节奏弹性：每周 30 小时则顺延约一周（1 月中下旬收尾）；每周 40 小时可提前到 1 月 8 日左右。讲座只看定向的：A4 前看 data 两讲、A5 前看 RLVR 一讲，1.5 倍速；其余靠理论基础跳过。每天结束 commit 一次，每周留约 15% 缓冲给 debug。

---

# A1 启动清单

官方低资源配置：TinyStories 训练约 40M tokens，M4 Max + 36GB 上 MPS 约 36 分钟，验证 loss 约 1.80（目标放宽到 2.00）。

## 0. 准备

- [ ] 磁盘空间：只跑 TinyStories 预留约 10GB；加上 OpenWebText 预留约 30GB（OWT 压缩包 4.6GB，解压后更大，再加 tokenized 数组和 checkpoint）。
- [ ] 插电源。长训练时用 `caffeinate -i <命令>` 防止睡眠中断。
- [ ] 不用 Anaconda 环境：这个 repo 用 uv 管理，Python 要求 >=3.12,<3.14，torch ~=2.11，uv 会自己装对版本。
- [ ] 仓库别放 Dropbox 文件夹：Dropbox Basic 已用 120.77%（12 月 13 日邮件），同步已停、不能再新增文件。每天 `git push` 就是备份；数据和 checkpoint 本来就不进同步盘，不影响 A1。Dropbox 清理/升级不急，等想处理时再列清单。

## 1. 建自己的 GitHub 仓库 + 拉代码

忽略 GitHub 账号里已有的 `cs336-assignment1-basics` 和 solutions fork，不从它们 clone/fork、不往里提交。从零新建一个仓库 `yliu182/cs336` 装全部作业，每个 assignment 用 git subtree 从官方 stanford-cs336 组织拉最新版（2026 版）放进子目录，能随时从官方 repo 拉更新：

```bash
brew install gh uv git   # 必须用 Homebrew 的 git：macOS 自带 git 没有 subtree 子命令        # 已装则跳过
gh auth login             # 浏览器授权，之后 push 不用输密码
gh repo create yliu182/cs336 --public
git clone https://github.com/yliu182/cs336.git
cd cs336
```

先建根目录 `.gitignore` 并提交为初始 commit（空仓库没有 HEAD，`git subtree add` 会直接报错；数据、checkpoint、环境都不进仓库）：

```bash
cat > .gitignore <<'EOF'
.venv/
.ipynb_checkpoints/
wandb/
**/checkpoints/
**/data/*.txt
**/data/*.gz
**/data/*.bin
*.pt
.env
EOF
git add .gitignore
git commit -m "chore: initial commit with gitignore"
git push -u origin main
git remote add a1-upstream https://github.com/stanford-cs336/assignment1-basics.git
git fetch a1-upstream
git subtree add --prefix=assignment1-basics a1-upstream main --squash
git push
```

确认拉到的是 2026 版（README 标题可能还写着 Spring 2025，以版本号为准：pyproject 应为 26.0.0，handout PDF 应为 Version 26.0.3 / Spring 2026）：

```bash
grep -m1 '^version' assignment1-basics/pyproject.toml
```

装环境并验证 MPS 可用（应输出 True 和一个有限数值）：

```bash
cd assignment1-basics
uv sync
uv run python -c "import torch; print(torch.__version__, torch.backends.mps.is_available()); x=torch.randn(1024,1024,device='mps',requires_grad=True); (x@x).sum().backward(); print(x.grad.abs().mean().item())"
```

之后每个 assignment 重复 subtree 三步（remote 名和 prefix 换成对应的）；官方有更新时 `git subtree pull --prefix=assignment1-basics a1-upstream main --squash`。提交习惯：一个组件一个 commit，push 前 `git status` 扫一眼确认没带上 data/ 和 .venv/；实验日志、loss 曲线图、生成样例 commit 进去，原始数据和 checkpoint 永远不进。

国内网络下 `uv sync` 卡住时，用清华 PyPI 镜像救急（只救急）：

```bash
UV_DEFAULT_INDEX=https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple uv sync
```

救急后检查 `git diff uv.lock`：如果锁文件里写进了镜像站的 URL，不要 commit 那版锁文件；直连恢复后重跑一次 `uv lock` 再提交，免得仓库锁死在镜像上。

## 2. 下载数据（先只下 TinyStories，OWT 用到再下）

macOS 自带没有 wget，用 curl 代替官方 README 的 wget 命令。带 `-C -` 断点续传（断了重跑同一条命令接着下），先下 23MB 的 valid 测速，顺畅再下 2.23GB 的 train：

```bash
mkdir -p data && cd data
curl -L -C - -O https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt   # 约 23MB
curl -L -C - -O https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt   # 约 2.23GB
ls -lh   # 大小对不上就是没下完，重跑同一条命令续传
cd ..
```

直连卡住时把域名换成镜像站、路径不变（hf-mirror 是第三方镜像，只下公开数据，别把 HF token 发给它；开着代理时国内镜像反而可能变慢，镜像要直连用）：

```bash
curl -L -C - -O https://hf-mirror.com/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
```

之后做 OpenWebText 时再下（约 4.7GB 压缩包）：

```bash
cd data
curl -L -C - -O https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
curl -L -C - -O https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_train.txt.gz owt_valid.txt.gz
cd ..
```

OWT 直连卡住同理换 hf-mirror 域名、加 `-C -` 续传。

开工顺序：先把 valid 小文件和 `uv sync` 跑通、确认 MPS 验证输出 True；train 大文件挂后台下（`caffeinate -i curl ...`），同时写 BPE 实现，别等下载；BPE 先在小样本上验证正确性、过 tokenizer 测试，再对全量 train 跑正式训练并记墙钟时间；收工前 commit + push 一次。

## 3. 实现顺序（每步过对应测试再往下）

- [ ] BPE tokenizer 训练 + encode/decode（vocab 10000，特殊 token `<|endoftext|>`）
- [ ] 把实现接到 `tests/adapters.py`，跑 `uv run pytest -k tokenizer` 相关测试
- [ ] Transformer 组件：Linear、Embedding、RMSNorm、SwiGLU、RoPE、注意力、Transformer block
- [ ] Cross-entropy、AdamW、学习率调度（warmup + cosine）、梯度裁剪
- [ ] 数据加载（np.memmap 读 uint16 数组）、checkpoint 保存/恢复、生成（temperature / top-p）
- [ ] 全部测试：`uv run pytest`

调试顺序：先在 CPU 上用小张量过测试和 overfit 单个 minibatch（loss 应快速降到接近 0），再切 MPS 跑正式训练。

## 4. Tokenize 数据

- [ ] 用训练好的 tokenizer 把 TinyStories train/valid 编码成 uint16 数组存盘（vocab 10000 < 65535，uint16 够用）
- [ ] 训练时用 `np.memmap` 懒加载，不要把整个数组读进内存

## 5. 本地训练配置（TinyStories 低资源版）

模型（官方起始超参）：vocab 10000、context 256、d_model 512、d_ff 1344、4 层、16 头、RoPE theta 10000。

训练量：batch 32 × 5000 步 × 256 = 40.96M tokens（官方完整版是 327.68M，本地外推约 4.8 小时/轮，先跑低资源版验证全流程）。

MPS 三条纪律：

- [ ] `device = "mps"`，模型和数据都放 MPS
- [ ] **不要**调用 `torch.set_float32_matmul_precision('high')`——官方实测 MPS 上 TF32 内核会静默出错、训练不稳定；全程 fp32
- [ ] `torch.compile` 可选，MPS 上只能用 `backend="aot_eager"`；先不加，确认正确后再加测速

其他：

- [ ] cosine 调度的衰减终点对齐到总步数（5000 步就衰减到 min lr）
- [ ] 每 250–500 步记录一次验证 loss + 墙钟时间（实验日志要用）
- [ ] checkpoint 至少存模型 + 优化器 + 步数，支持中断恢复
- [ ] 固定随机种子，记录每轮实验的超参和结果

预期：约 36 分钟跑完，验证 loss 约 1.8，生成文本能读但不算流畅。达不到先查：数据是否正确 tokenize、学习率是否调过、loss 曲线形状是否正常。

## 6. 本地 Jupyter notebook 调试

在 `assignment1-basics/` 目录里执行。只给项目加 ipykernel 作为 dev 依赖，JupyterLab 本身用临时环境跑，不污染项目依赖：

```bash
uv add --dev ipykernel
uv run --with jupyter jupyter lab
```

新建 `notebooks/debug.ipynb`，第一个 cell 先确认 kernel 用的是项目环境、MPS 可用，并开启自动重载（改了 `cs336_basics/` 里的 .py 后 notebook 里 import 的模块会自动更新）：

```python
import sys, torch
print(sys.executable)                      # 应包含 assignment1-basics/.venv
print(torch.__version__, torch.backends.mps.is_available())
%load_ext autoreload
%autoreload 2
```

使用纪律：

- notebook 只做探索和 debug：小张量验 shape、和 `tests/fixtures/` 的参考值对比、画 loss 曲线。
- 正式实现写回 `cs336_basics/` 的 .py 文件，用 `uv run pytest` 验证；长训练用脚本跑（可加 caffeinate），不要挂在 notebook kernel 上，kernel 死了训练就没了。
- autoreload 对已创建的类实例不生效，改了类定义后行为怪异就重启 kernel。
- commit 前清掉 notebook 输出（Kernel → Restart & Clear Output），避免把大输出和本地路径提交进 repo。

## 常见坑

- `uv run pytest` 一开始全是 NotImplementedError 是正常的，adapters 没接之前就这样。
- MPS 上某个 op 报错或极慢：先确认没有 float64 张量混进去；调试时可临时 `PYTORCH_ENABLE_MPS_FALLBACK=1` 回退 CPU，但正式训练别开，会慢很多。
- 训练 loss 不降：先 overfit 单 batch 验证实现，再怀疑超参。
- 内存压力：关掉浏览器等大户；batch 32 对 36GB 很宽松，不用为了省内存降 batch。
