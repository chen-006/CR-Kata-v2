# Kata 公开信息搜索

[English](SEARCH.md) · [验证记录](SEARCH_RESULTS.md) · [公开观测格式](OBSERVER_ABI_4.md)

按时间自动分配评估次数请看[自适应搜索](ADAPTIVE_SEARCH.md)。下文说明手动选择评估上限的用法。

CPU 可以先试每步最多 4 或 8 次额外评估，支持 CUDA 的机器可以从 16 次开始。单机用 `time_ms=205`，共享设备先试 `time_ms=150`。在部署机器上跑一整局，检查最大值和实际完成的评估次数。也可以用[自动选档工具](#自动选择评估上限)。

## 准备

在项目根目录使用 Python 3.10+ 和 x86-64-v3 CPU。已有带二进制和权重的离线包时，安装 PyTorch 和 NumPy 后可以直接校验并测时。

```sh
python -m pip install -r requirements-eval.txt
python scripts/fetch_search_weights.py --verify-only
python scripts/bench_search.py --device cpu --threads 4 --evals 8 --steps 1440
```

从源代码开始时，先装同一份 Python 依赖，另外执行以下步骤。脚本按版本和 SHA-256 下载五个文件，会保留校验失败的已有文件供检查。

```sh
python scripts/fetch_search_weights.py
python scripts/build_search.py -j 2
```

Linux 用 g++，Windows 用带线程支持的 MinGW-w64 g++。构建输出在 `sim/build/`。实际接入只需要搜索库和公开观测。计时、对战、复盘与集成测试还需要原有裁判库。Linux 运行 `sh sim/build_capi_v2_linux.sh`，Windows 用以下命令，或按[原版说明](../README_CN.md)放置预编译的 DLL。

```powershell
powershell -ExecutionPolicy Bypass -File sim\build_capi_v2.ps1 -RebuildAll
```

## 接入一席

```python
import torch
from runtime.kata_search import SearchConfig, SearchEngine

torch.set_num_threads(4)  # 示例。CUDA 推理可从 1 开始
cfg = SearchConfig(evals=16, time_ms=205, ticks=35, replies=4)

with SearchEngine(cfg, device="cpu", sim_workers=1) as engine:
    seat = engine.new_seat(side=0, seed=123)
    try:
        for words, effects in public_packets():  # 由宿主提供
            slot, tile = seat.decide(words, effects)
            send_move(slot, tile)  # 由宿主提供
    finally:
        seat.close()
```

在开局前创建并预热引擎。可在多场对战间复用引擎，每席独占一个 `SearchSeat`，同一席顺序调用。换局时先 `seat.reset(side=1, seed=456)`。每 5 tick 调用一次，从 tick 0 开始，没有可出动作也要传包。中途接入或失去同步时，当前局会回退到根策略。

* `words` 是 `uint32[3712]`，`effects` 是 `uint32[4,576,4]`。使用 Schema 4.2 的公开包，预测窗口 60，idle mode 1。拒绝包含私有字段的观测。
* `decide` 返回 `(0,0)` 等待，或 `(1..4, y*18+x)` 出手牌，技能为 `(5..6, 0)`。Wave-3 的 `seat.act(...)` 另行转换成从零开始的槽号或 `None`。同一步只调用一种接口。
* 可临时用 `seat.decide(words, effects, evals=4, time_ms=120)` 降低上限，下一步自动恢复。设为 0 仍会更新公开历史。要超过初始上限，请在局前用更高的配置建立引擎。
* `seat.last_evals` 给出本次及时收到结果的额外评估行数，`seat.reason` 记录最后一个决策阶段或回退原因。

## 次数、时间和算力

| 参数 | 实际含义 |
|---|---|
| `evals` | 根策略之外允许评估的局面行数上限，范围 0–4096。0 和 1 保留根动作，2 起可比较不同选择。强制等待、根策略等待或命中斩杀规则时可为 0。|
| `ticks` | 一手推演的前进量，默认 35 tick，包含指令延迟。|
| `replies` | 对手八张牌都亮出后，可留给应手的候选数上限。0 关闭。每个应手消耗一次策略和一次叶评估。默认 16 次预算最多用于 8 个首层局面、4 个应手策略和 4 个应手后的局面。|
| `time_ms` | 单次调用的目标用时，允许大于 0 且不超过 250。内部截止点为 `min(235, 0.97*time_ms)` 毫秒。|
| `sim_workers` | 每席并行模拟数，1–8。缺省为 1。单局有多余 CPU 核心时可试 2 或 4。|
| `batch` | 同时服务的独立对局数。单局用 1。大于 1 时合并网络请求，每席分批取回叶评估。|

一次神经网络批处理可含多行。CUDA Graph 为固定形状补齐的无效行不参与选择。模拟器前进、合法性检查和根策略不计入额外评估行数，花费的时间都计入决策。若某个请求超过内部时限，它可以在后台完成，迟到的结果会被丢弃。

单席比较的建议命令如下。使用 `fast_bf16` 需要本机支持，可能改变动作。CUDA 默认在支持的 GPU 上采用补偿 BF16，较早的设备或 PyTorch 版本退回 FP32。CUDA Graph 不兼容时加 `--eager`，在程序中传入 `graph=False`。

```sh
python scripts/bench_search.py --threads 4 --evals 8 --steps 1440 --out runs/cpu.json
python scripts/bench_search.py --threads 4 --evals 8 --steps 1440 --fast-bf16 --sim-workers 2 --out runs/fast.json
python scripts/bench_search.py --device cuda --threads 1 --evals 16 --steps 1440 --games 2 --out runs/gpu.json
```

`all_ms` 计量一次 `act`，`all_total_ms` 从裁判提取公开观测前开始计时。检查 `total_overruns` 和 `evaluations`，超出 250 ms 时测试返回非零状态。初始化单独计量。缩短时限或降低并发可以留出更多余量。对于操作系统抢占、设备暂停和驱动阻塞，Python 不能保证硬实时上界。

当宿主从提取观测前就开始计时时，用 `--budget-from-read` 测试同样的计时口径。这里把提取耗时从本步的 205 ms 中扣除。超出时间的包仍送入接口，以便维护连续的公开历史。

```python
import time

start = time.perf_counter_ns()
words, effects, fault = battle.extract_obs_v4_public(side)
if fault:
    raise RuntimeError("Public observer fault")
remaining = max(0.001, cfg.time_ms - (time.perf_counter_ns() - start) / 1e6)
slot, tile = seat.decide(words, effects, time_ms=remaining)
```

## 单席独立进程

设备可能长时间阻塞时，可让宿主在单独进程外计时。每席一个常驻进程和一套模型，启动阶段在开局前完成。下面以模块中的普通函数为例，桌面脚本要在 `if __name__ == "__main__":` 保护下调用它。使用 `spawn` 时需要可导入的主文件。

```python
import time
from runtime.isolated_search import IsolatedSeat
from runtime.kata_search import SearchConfig

def play(battle, active, send_move):
    cfg = SearchConfig(evals=16, time_ms=150)
    with IsolatedSeat(cfg, device="cuda", threads=1, sim_workers=2) as seat:
        seat.reset(side=0, seed=123)
        while active():
            start = time.monotonic_ns()
            w, e, fault = battle.extract_obs_v4_public(0)
            if fault:
                raise RuntimeError("Public observer fault")
            send_move(*seat.decide(w, e, started_ns=start))
```

* 宿主最多等待 `min(time_ms, 220)` ms，含提取观测、跨进程传输和计算。省略 `started_ns` 时从进入 `decide` 开始计时。使用 `time.monotonic_ns()`，避免和系统日期时间混用。
* 过期返回 `(0, 0)`，`reason` 为 `host_timeout`。宿主必须照返回值执行。下一步开始时只提交上一步实际采用的动作。子进程迟到的结果会被丢弃，依旧按顺序处理公开历史。已超时的动作不会被悄悄补打。
* 独立进程缓解模型和驱动卡顿。若宿主本身被抢占，或裁判提取观测已经用完时间，仍可能超时。这里不承诺硬实时上界。每局结束后可直接 `reset` 开下一局，离开上下文时清理工作进程。
* 用 `python scripts/bench_search.py --isolated --device cuda --threads 1 --evals 16 --time-ms 150 --sim-workers 2 --steps 1440` 单独测试这一模式。测试双席各加载一套模型，单席部署只需一套。原来的 Wave-3 适配器共享批推理，没有启用进程隔离。

## 自动选择评估上限

用目标机器和实际部署时的并发量逐档测时。每档重新启动进程，初始化单独计时。生成的文件放在一个新目录中，含逐步耗时、回退原因和选档结果。默认测完整一局，建议增加到两局。只测开局容易漏掉后期的应手和大场面。下例中共享 GPU 预留了较多时间给宿主。

```sh
python scripts/tune_search.py --out runs/tune_cpu --threads 4 --caps 2 4 8 --games 2
python scripts/tune_search.py --out runs/tune_gpu --device cuda --threads 1 --sim-workers 2 --caps 8 16 32 --games 2 --time-ms 150
python scripts/tune_search.py --isolated --out runs/tune_isolated --threads 4 --sim-workers 2 --caps 2 4 8 --games 2 --time-ms 180
```

默认要求从读取观测开始的峰值低于 230 ms、至少尝试搜索 12 次、其中至少 75% 收齐所配置的评估次数，且没有根网络超时、采样超时或同步失败。等待和强制等待不参与完成率分母，搜索开始后因时间不足而返回零行的尝试计入分母。分别用 `--safety-ms`、`--min-searches`、`--min-fill` 调整前三项。工具返回合格档位中的最高上限。它只测性能，不能推断哪一档的胜率更高。

保持 `--budget-from-read` 的计时方式，换机器或改变并发量后重新测一次。若没有合格档位，程序退出码为 2，`recommended_evals` 为 `null`。检查 `rejected`，样本不足时增加步数，超时时减小时间预算或并发量，完成率低时增加更小的档位。

普通模式下，可以直接复用 `summary.json` 中的参数。

```python
import json
from pathlib import Path
import torch
from runtime.kata_search import SearchConfig, SearchEngine

profile = json.loads(Path("runs/tune_cpu/summary.json").read_text())
if profile["recommended_evals"] is None:
    raise RuntimeError("No tested configuration qualified")
torch.set_num_threads(profile["torch_threads"])
cfg = SearchConfig(**profile["config"])
engine = SearchEngine(cfg, **profile["engine"])  # 使用结束调用 engine.close()
```

使用 `IsolatedSeat` 时加 `--isolated` 重新选档，保持 `--parallel 1`。计时包含进程间通信。出现一次宿主超时就淘汰该档。用相应的汇总文件替换上文 `play` 中构造配置和座席的两行，沿用上面的 JSON 读取与空值检查。

```python
cfg = SearchConfig(**profile["config"])
with IsolatedSeat(cfg, **profile["isolated_seat"]) as seat:
    seat.reset(side=0, seed=123)
    # 继续使用上面的决策循环
```

## 搜索过程

1. 用 `enhanced_actor.npz` 和原版 `weights/decision.json` 确定时机。保留原采样器选中的动作和公开斩杀规则。
2. 从合法卡牌里筛出策略分较高的选项，挑选落点时降低近邻权重，减少相似分支。对每一手在独立的 C++ 模拟器里向前推演。
3. `actor_u008100.npz` 与配套的 `aux_heads_u008100.npz` 评估叶节点。只取训练所用的前 51 个价值分箱。价值头位于密集落点头之前，叶节点可以跳过落点头和 EffectOracle 的计算。非终局用 `atanh(0.97*v)` 加卡牌与落点的策略先验，已判胜负的分支优先按终局结果处理。
4. 得到对手全部八张牌的公开记录后，用重建的卡序预测一次对手应手，复评首层领先的分支。默认按 55% 权重合入应手后的价值。只完成首层就用首层结果。推演来不及就保留原版出牌，根网络都未及时返回时等待。
5. 每步根据可见手牌、下一张、圣水、塔血、单位和出牌记录校正副本。副本使用固定的合成随机种子。宿主给出的每局种子只用于策略采样。对方未公开的卡牌和待执行指令、随机散射、弹道及计数器可能使推演偏离实战。重建只针对默认 11 级规则。

## 对战与复盘

```sh
python -m unittest discover -s tests -v
python scripts/kata_duel.py --device cpu --threads 4 --envs 1 --workers 1 --pairs 1 --search '{}' --timed --trace --out runs/example
python scripts/audit_search_replay.py runs/example
```

上面示例使用 Bash。旧版 PowerShell 可把含引号的 JSON 存入变量并按本机原生命令规则传参，使用 `'{}'` 即可采用默认搜索配置。每次对局都用新输出目录。

* `--timed` 按真实时限调用搜索席，统计公开观测送达后的耗时。原版对手不设时限。省略它会让计划中的搜索全部执行，适合离线比较，不代表在线表现。
* 不传 `--search` 则两席使用原策略。传入 `--search '{"evals":8,"replies":0}'` 可只测一层。原版和搜索版共享同一根策略权重。
* 每对比赛固定两个物理牌组和随机种子，两种策略互换座位。置信区间按整对抽样。使用项目训练牌库划分开发、选型、测试集合，测试集合只用于本次搜索改动的独立检验。
* 复盘工具用裁判重打日志里的双方动作，核对手牌、圣水、塔血、胜负、换边配对和耗时摘要。副本按自己的视角独立观察。每 100 tick、己方出牌或对方新亮牌时统计观测相似度。加 `--limit 8` 仅重放前 8 局，`full_run` 仍为整份日志的成绩。

## 导出与 Wave-3

```sh
python scripts/export_search_bot.py runs/portable --evals 16 --time-ms 205 --device cuda --batch 16
```

保留整个导出目录，用其中的 `bot.py` 接入。文件内固定参数和依赖哈希，加载时逐一验证。只导出当前平台的搜索库。若两个库都已安装，可加 `--target both`。单局用 `--batch 1`。也可以直接使用完整仓库的 [bt512/search_bot.py](../bt512/search_bot.py)，其固定配置为 CUDA、并发 16、每步至多 16 次额外评估。

在 Windows x64 上按[官方说明](../bt512/README_CN.md)准备评测包和环境。从评测包目录执行，路径换成本机位置。

```powershell
$bot = "D:\Kata\runs\portable\bot.py"
python benchmark.py smoke --bot $bot
python benchmark.py replay --bot $bot --out runs/search16
python benchmark.py score --bot $bot --out runs/search16
```

同一轮须保留完全相同的候选、权重、依赖和评测环境。改动任何一项请使用新目录。完整 BT512 需要 512 局和 1760 局校准数据。双人直战、分段拟合和计时压力测试各自独立。
