# 三层公开搜索 · 64 / 128

**Deep search** adds optional three-layer public forward search to the released gate_sharp policy. Use `deep=True` with an evaluation cap of 64 or 128. The `apex` profile counts extra full-network rows. The optional `compact` profile includes small action scores in that count. See the example and timing table below. A wall-clock limit can stop search at any layer.

[依赖、编译与公开观测](SEARCH_CN.md) · [English setup](SEARCH.md) · [接口定义](OBSERVER_ABI_4.md)

## 怎么选

仅指定每步毫秒数时，使用[自适应版](ADAPTIVE_SEARCH.md)。下面介绍固定次数模式。

**高算力机器先试 Apex 128，想在有限时间内多算到第三层就试 Compact 64。** 两档都可以设为 64 或 128。CPU 和共享 GPU 建议使用独立进程，并在运行时检查最大耗时。计时从模型加载和预热完成后开始。

| 模式 | 上限 | 第一层 | 第二、第三层各自的上限 | 用满时的总组成 |
| --- | ---: | --- | --- | --- |
| Apex | 64 | 32 个局面价值 | 8 次策略预测和 8 个局面价值 | 64 次 Apex |
| Apex | 128 | 64 个局面价值 | 16 次策略预测和 16 个局面价值 | 128 次 Apex |
| Compact | 64 | 34 个候选打分，保留 6 个做价值评估 | 2 条分支，每条至多 5 个动作打分和 1 个局面价值 | 54 次轻量，10 次 Apex |
| Compact | 128 | 80 个候选打分，保留 8 个做价值评估 | 2 条分支，每条至多 9 个动作打分和 1 个局面价值 | 116 次轻量，12 次 Apex |

评估数是**根策略之后**完成并交回的网络样本数。一次批推理处理 n 行计作 n 次，CUDA 图填充行不计入。用时预算包含根策略和模拟器。超时任务可能已经在设备上开始运算，只有按时取回的结果能参与决策。无牌可打、根策略等待、直接斩杀、合法落点不足、终局或剩余时间不足时，实际计数会降低。`last_evals` 是总数，`last_fast` 是其中的轻量打分次数，`last_depth` 是实际完成的层数，`reason` 给出停止原因。两种模式的相同数字对应不同的推理成本。

## 单局接入与 250ms

原版和已有的 `bt512/search_bot.py` 入口保持原有配置。新入口 `bt512/deep_bot.py` 读取下列环境变量，**加载模块前设置**。默认使用 Apex 128。需要进程保护时设置 `KATA_GUARD=1`，只开一席，创建进程的宿主代码放在 `if __name__ == "__main__"` 下。

| 变量 | 取值与用途 |
| --- | --- |
| `KATA_SEARCH` | `apex` 或 `compact` |
| `KATA_EVALS` | `64` 或 `128` |
| `KATA_MS` | 每步内部时间，Apex 默认 215，Compact 默认 170 |
| `KATA_DEVICE` | 有 CUDA 时默认 `cuda`，否则 `cpu`。CUDA 候选启用快速 FP16 |
| `KATA_SIM_WORKERS` | 每席模拟线程数，默认 1，范围 1 到 8 |
| `KATA_BATCH` | 同进程共享推理的并发席数，默认 1 |
| `KATA_GUARD` | `1` 独立进程，`0` 同进程。默认 0 |
| `KATA_THREADS`、`KATA_BF16` | 独立进程的 CPU 线程数和快速 BF16 开关，默认 1、0。仅在支持 BF16 的 CPU 上启用后者 |

下面是自有宿主的单局集成方式。`read_packet` 和 `play` 由宿主提供。Windows 也需要主入口保护。每局每席一个实例，先预热，按顺序传入每 5 tick 一次的 V4 公开包，从第 0 tick 开始。`(0, 0)` 表示等待。直接使用 Wave-3 接口时，`Bot.act` 转为从零开始的槽号或 `None`。

```python
from time import monotonic_ns
from runtime.isolated_search import IsolatedSeat
from runtime.kata_search import SearchConfig

def run_game(read_packet, play, side, seed):
    cfg = SearchConfig(evals=128, deep=True, time_ms=211,
                       q_filter=True, compact_replies=True)
    with IsolatedSeat(cfg, device="cpu", threads=4, fast_bf16=True, sim_workers=2) as bot:
        bot.reset(side=side, seed=seed)
        while True:
            start = monotonic_ns()
            packet = read_packet()
            if packet is None:
                return
            move = bot.decide(*packet, started_ns=start, evals=128)
            play(*move)
```

可把单步 `evals` 降到 64 或 0。0 仍维护公开历史。若宿主已在调度多局，可用 `SearchEngine(cfg, device="cuda", batch=...)` 和 `engine.new_seat(side=..., seed=...)` 共享推理。配置里需显式开启 `fast_fp16=True` 才匹配本次 T4 候选的精度。算到一半会保留已完成层的最佳动作。同进程时 GPU 调度、Python 线程争用及系统抖动可能越过软时限。

独立进程的宿主最多等待 `min(220, time_ms)` 毫秒。超时返回等待并记录 `host_timeout`，丢弃迟到动作，下回合只确认宿主实际执行的动作。传入读包前的 `time.monotonic_ns()` 可以把取观测时间算入预算。宿主本身如果被操作系统长时间挂起，仍然可能超过 250ms。先在部署环境做整局测量。

## 搜索在算什么

1. 根策略决定是否出手。保留其原始动作，按卡牌和落点先验生成分散的合法候选。Compact 用轻量网络筛选，保留原动作和一部分高先验动作。
2. 用公开信息重建模拟器，第一层推进 35 tick。后两层复用存活分支，最远看到 105 tick。对方 8 张牌尚未全部公开时，只推演己方续招。全部公开后才按公开历史推断对手回手，再考虑己方下一手。预测可能与真实手牌有偏差。
3. Apex 逐层用策略头选续招、价值头评局面。Compact 用轻量回复模型，在两条分支上连续推演，把第二和第三层的价值请求合成一次批推理。价值在 logit 空间组合，对手回手权重 0.55，己方续招权重 0.35。真实终局结果优先。
4. 轻量模型只在既有对本体的 `dev` 和 `select` 记录上拟合及选轮。动作价值模型用了 12,377 个局面、161,848 个候选。回复模型学习在实际落点和 15 个随机合法备选中识别出牌。训练和推断都不把对手 ID、隐藏手牌、对局胜负或测试集记录作为特征。公开训练轨迹重放由独立裁判负责。

## 复测与导出

以下命令在仓库根目录运行。离线包已经包含权重和 Linux / Windows x86-64 库。源码安装见[构建步骤](SEARCH_CN.md#准备)。CPU 无快速 BF16 支持时，删除 `--fast-bf16` 并重新计时。

```sh
python -m pip install -r requirements-eval.txt
python scripts/fetch_search_weights.py --verify-only
python -m unittest discover -s tests

python scripts/kata_duel.py --out runs/cpu64 --split test --seed 925246 --offset 6 --pairs 3 --device cpu --threads 4 --timed --isolated --envs 1 --workers 1 --sim-workers 2 --fast-bf16 --trace --search '{"deep":true,"evals":64,"time_ms":211,"q_filter":true,"compact_replies":true}'
python scripts/audit_search_replay.py runs/cpu64 --out runs/cpu64/audit.json

python scripts/export_search_bot.py runs/export128 --target both --device cuda --time-ms 215 --evals 128 --deep --fast-fp16
```

导出的是同进程 `bot.py` 与依赖，需一起复制。导出 Compact 时追加 `--q-filter --compact-replies`。独立进程用完整离线包或源码入口。对局和导出目录须使用新路径。

## 局部 BT 的复算

只将原版 `gate_sharp`、`golemsmash_latest`、`kata_r3_102m_u2300`、`cr_rl_public_ppo_724m` 作为对手。不使用其他机器人、旧 16 档战绩或全榜分值拟合。每个实验中 64 和 128 对这四个对手各打两边，另取原版本体对三个对手的同开局成绩连接相对强度。原始对手成绩无计时处罚。种子、牌组、座位与策略随机种子均由记录核验。

以本体为 0，使用 `P(i 胜 j) = 1 / (1 + 10^((BT_j - BT_i) / 400))`。每个自由参数有独立标准差 400 的零均值正态先验，防止小样本全胜产生无穷估计。每个对手分别按开局重采样，保留两边座次和全部版本的对应关系，做 5,000 次配对 bootstrap。只有两三个开局时区间会很不稳定。该分数仅描述这组对手，无法换算成正式 BT512 榜单涨分。

`strict` 把候选任一步达到 250ms 的对局计为负，`raw` 保留原始比赛结果。直打本体用 `decide` 耗时，三强用官方记录中候选席的最大单步时间，后者含取观测与适配。训练、加载和预热均在决策计时外。官方评测包单独下载。T4 不支持 R3 所需的原生 BF16 输入、FP32 输出矩阵乘，测试时先将输入舍入到 BF16 再用 FP32 乘加，关闭 TF32。这是一次兼容性对照，未获官方评分认证。

解开证据包后，将 `E` 指向证据根目录。也可以只传入 `analysis/plain/matched.jsonl` 给评分器，无需模型和 GPU。下面最后一行可选，会重放训练记录并重建两个轻量模型。

```sh
E=/path/to/Kata-Deep-Evidence
python scripts/deep_rating.py "$E/analysis/plain/matched.jsonl" --out runs/plain_bt.json
python scripts/deep_collect.py --duels "$E/runs/a" --waves "$E/runs/plain" --reference "$E/reference" --out runs/plain_verified
python scripts/deep_collect.py --duels "$E/runs/b" --waves "$E/runs/fast" --reference "$E/reference" --out runs/fast_verified
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/distill_deep.py --out runs/rebuilt "$E"/teacher/*
```

重新打三强用 `scripts/deep_wave.py --bt /path/to/CR-BT512 --out runs/plain --pairs 2 --ms 222`，两档共 8 局并发，每个对手各 2 个换边开局。Compact 实验用 `--pairs 3 --ms 170 --config '{"q_filter":true,"compact_replies":true}'`。需具备原版评测包的全部依赖与裁判运行环境。计时搜索对并发、系统负载和 GPU 型号敏感，同一个种子复赛也可能产生不同动作。
