# A股 CSI 指数增强研究框架（教学仿真）

沪深300多因子、中证1000多因子、行业中性残差动量。三条策略共用同一套约束、回测和绩效，差别在股票池、基准和 alpha。全部可以离线复现，不需要行情账号。

> **这不是投资建议，也不是实盘系统。** 仓库里没有券商接口、没有账号、没有真实行情。下面所有收益、跟踪误差和信息比率都来自带随机种子的合成数据。绝对收益里含有人为设定的市场漂移，不能当成沪深300或中证1000的历史表现，更不能当成管理规模或审计业绩。

## 指数增强在做什么

指数增强在基准指数上保持多头、接近满仓，用有限的主动权重去换取相对基准的超额。组合仍旧“像指数”，但允许在个股和行业上偏离基准。评价它看的是超额，不是绝对涨跌：

- **超额收益**：组合收益减去基准收益
- **跟踪误差**：超额收益的波动
- **信息比率**：超额收益除以跟踪误差

本仓库做的是中低频版本：默认月频，在月末用当时已经知道的数据算出权重，赚下一个月的收益。也可以改成周频，或每 3 期调一次（月频下近似季度）。

## 三条策略

| 代码 | 名称 | 基准 | Alpha | 和另外两条的差别 |
| --- | --- | --- | --- | --- |
| `csi300` | 沪深300指数增强 | 合成大盘、市值加权 | 价值、动量、质量、低波的复合 | 价值+质量权重大，主动风险更紧 |
| `csi1000` | 中证1000指数增强 | 合成中小盘、市值加权 | 同一套多因子框架 | 动量权重最高，跟踪误差和个股偏离更宽 |
| `residual` | 行业中性残差动量增强 | 默认中证1000，可改沪深300 | 行业（和市值）中性后的残差动量 | 不用 EP、BP、ROE、低波，也不用总收益动量 |

多因子和残差动量是两种信号，不是把同一打分换了个名字。

**多因子**先算五个原始指标，再做缩尾、行业中性、市值中性、截面标准化，然后加权：

| 因子 | 定义 | 方向 | 沪深300 | 中证1000 |
| --- | --- | --- | --- | --- |
| `ep` | 盈利 / 市值 | 越高越好 | 28% | 18% |
| `bp` | 净资产 / 市值 | 越高越好 | 22% | 12% |
| `momentum` | 12-1 收益（周频 52-4） | 越高越好 | 15% | 35% |
| `quality` | 盈利 / 净资产 | 越高越好 | 25% | 20% |
| `low_vol` | 过去一年收益波动的相反数 | 越稳越好 | 10% | 15% |

12-1 的意思是：用过去 12 个月的复利收益，但丢掉最近 1 个月。周频则是 52 周丢掉最近 4 周。

**残差动量**不看这些基本面。每个月把个股收益对行业（以及上一期的对数市值）做回归，留下残差；再把过去 12 个月的残差加总，同样丢掉最近 1 个月。价格动量问的是“谁涨得多”，残差动量问的是“去掉行业和市值之后，谁还在涨”。默认基准是中证1000，这样它可以和中证1000多因子放在同一条指数上对比。`--residual-universe csi300` 会改去跟踪沪深300。

行业中性是信号步骤。就算信号已经中性，组合仍然受行业主动上限约束。两件事不要混在一起。

## 风险约束

主动权重 \(h = w - b\)，\(b\) 是基准权重。三条策略都解同一类约束，只是预算不同：

- 满仓、只做多：\(\sum w_i = 1\)，\(w_i \ge 0\)
- 个股主动上限：\(|w_i - b_i| \le c_{\text{name}}\)
- 行业主动上限：\(\left|\sum_{i \in g}(w_i - b_i)\right| \le c_{\text{ind}}\)
- 绝对权重上限：\(w_i \le c_{\max}\)。如果某只基准成分已经更重，上限放宽到该权重，保证基准本身是可行组合
- 事前跟踪误差上限：\(\sqrt{h^\top \Sigma h \cdot P} \le \sigma_{\text{TE}}\)。\(\Sigma\) 是持有期收益的收缩协方差，\(P\) 是一年的期数

|  | 沪深300多因子 | 中证1000多因子 | 残差动量（中证1000） |
| --- | --- | --- | --- |
| 事前跟踪误差 | 4.5% | 7.0% | 6.0% |
| 个股主动 | 1.0% | 1.5% | 1.5% |
| 行业主动 | 2.0% | 3.0% | 2.5% |
| 绝对权重 | 8% | 8% | 8% |

跟踪误差是**上限**，不是目标必须打满。个股和行业上限经常先绑住，实现的跟踪误差会低于预算。种子 42 的沪深300期末持仓里，「基础化工」的行业主动是 **-2.00%**，正好打在行业上限上；不少个股主动打在 ±1%。

打分到权重的做法是对角均值-方差倾斜，再投影回约束集：标准化后的分数除以收缩方差，去掉行业和市值暴露，然后找一个缩放，使事前跟踪误差尽量靠近上限但不超过它。这不是商用二次规划求解器。投影是确定的，测试直接检查权重和、非负、个股上限、行业上限和跟踪误差上限。

个股可以超配、行业同时低配。行业上限约束的是行业内主动权重之和，不是“这个行业里不允许有超配的股票”。

## 数据和回测

演示股票池是缩小的：默认沪深300风格 **80** 只、中证1000风格 **120** 只，十个行业标签（银行、非银金融、食品饮料、医药生物、电子、电力设备、计算机、机械设备、基础化工、交通运输）。代码是 `SH600xxx` / `SZ300xxx` 这种外形，不是真实挂牌证券，行业也不是这些代码的真实申万分类。两个股票池不重叠，大盘的初始市值中位数明显高于中小盘。基准在各自股票池内按市值加权。

收益由市场、行业、温和的市值溢价、下面这些特征溢价，以及一个轻微自相关的特质冲击相加，再变成简单收益。特征溢价用的是**上一期**已经能看到的信息，和策略下单时能看到的是同一套：

| 特征 | 月度对数收益上，每个截面 z 的加载 |
| --- | --- |
| EP | 0.12% |
| BP | 0.06% |
| 动量 | 0.16% |
| 质量 | 0.10% |
| 低波 | 0.04% |
| 特质收益 AR(1) | 0.10 |

所以种子 42 上出现正超额，只说明“信号和数据生成过程是对齐的”。它不是对真实 A 股溢价的估计。这些加载写在 `src/index_enhancement/data/synthetic.py` 里，测试会防止有人把它们调到大得不像话。

前 24 个月用来形成动量和协方差，不进入绩效。默认样本从 2015-01 生成到 2024-12，绩效从 2017-01 起算，共 96 个月。

调仓在 \(t\) 收盘，只读 \(0..t\) 行，赚 \(t+1\) 的收益。两次调仓之间权重随成分涨跌漂移。交易成本是单边换手乘以单边基点，默认 15 bps，从调仓后那一期的组合收益里扣除。单边换手是权重向量 L1 距离的一半。第一期的换手是相对基准的建仓偏离。这个 15 bps 是教学用的一揽子假设（佣金、价差、卖出印花税的一半），不是某家券商的费率。

真实持仓数据可以接到 `src/index_enhancement/data/adapters.py` 的 `LicensedDataAdapter.load`。它现在会明确报错。不要把 token、终端账号或爬虫写进这个仓库。面板需要的列是：简单收益、价格、市值、净资产、滚动盈利、行业、以及在指数内和为 1 的基准权重。

## 安装和运行

需要 Python 3.10 及以上。

```bash
git clone https://github.com/vardymao/A-share-CSI-index-enhancement.git
cd A-share-CSI-index-enhancement
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
python -m index_enhancement --strategy all --seed 42
```

`pytest` 不联网，大约几秒。上面这条回测在普通笔记本上大约十几秒。

只跑一条、改频率、改调仓、或把表写成 CSV：

```bash
python -m index_enhancement --strategy csi300 --seed 42
python -m index_enhancement --strategy csi1000 --seed 42
python -m index_enhancement --strategy residual --residual-universe csi1000 --seed 42
python -m index_enhancement --strategy residual --residual-universe csi300 --seed 42
python -m index_enhancement --strategy all --rebalance-every 3 --seed 42
python -m index_enhancement --strategy csi300 --freq W --months 120 --seed 42
python -m index_enhancement --strategy all --seed 42 --output outputs/summary.csv
```

`--months` 是日历月数。周频会自动换成相应的周数。样本太短（动量和协方差还排不满）会直接退出并说明至少需要多少期。

在 Python 里调用：

```python
from index_enhancement.data import generate_market
from index_enhancement.strategies import build_csi300_strategy
from index_enhancement.backtest import run_backtest

panel = generate_market(seed=42)
result = run_backtest(panel, build_csi300_strategy(), cost_bps=15)
print(result.metrics["information_ratio"])
```

## 种子 42 的合成结果

命令就是上一节的 `--strategy all --seed 42`：月频、每期调仓、单边 15 bps、80 / 120 只股票。绩效区间 **2017-01-31 至 2024-12-31**，96 个月。

| 策略 | 年化收益（净） | 基准年化 | 年化超额（算术，净） | 跟踪误差 | 信息比率（净） | 最大回撤 | 年化单边换手 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 沪深300指数增强 | 18.19% | 17.20% | 0.89% | 1.50% | 0.59 | 18.22% | 79.74% |
| 中证1000指数增强 | 21.86% | 20.06% | 1.47% | 2.59% | 0.57 | 18.73% | 168.73% |
| 行业中性残差动量（中证1000） | 20.86% | 20.06% | 0.68% | 2.41% | 0.28 | 19.46% | 187.31% |

同一条路径上，扣费前的信息比率分别是 0.67、0.67、0.40。年化成本拖累分别是 0.12%、0.25%、0.28%。残差动量的月度胜率是 48.96%，信息比率仍为正，因为赢的月份平均更大。换一个种子，这些数字会变。

18% 左右的绝对年化来自合成序列里写死的正漂移，不是沪深300“这些年赚了 18%”。值得看的是超额、跟踪误差、信息比率、回撤和换手。跟踪误差低于上表里的事前预算，是因为个股和行业上限先绑住了。中证1000两条策略的年化单边换手超过 160%，月频上每个月都在调整一个噪声较大的截面排名，成本已经体现在“净”信息比率里。

终端还会打印期末行业主动，以及超配、低配最多的五只股票。对照表长这样：

```text
策略                                   年化超额       跟踪误差     信息比率       最大回撤       年化换手
沪深300指数增强                       0.89%      1.50%     0.59     18.22%     79.74%
中证1000指数增强                      1.47%      2.59%     0.57     18.73%    168.73%
行业中性残差动量增强（中证1000）      0.68%      2.41%     0.28     19.46%    187.31%
```

## 指标定义

设组合净收益为 \(r_p\)，基准收益为 \(r_b\)，超额 \(a = r_p - r_b\)，样本长度为 \(n\) 期，一年 \(P\) 期。

- 年化收益（几何）：\((\prod (1+r_p))^{P/n} - 1\)。基准同样计算
- 年化超额（几何）：两条几何年化之差
- 年化超额（算术）：\(\bar a \times P\)。信息比率用的是这个
- 跟踪误差：\(a\) 的样本标准差（\(n-1\)）乘以 \(\sqrt{P}\)
- 信息比率：算术年化超额 / 跟踪误差。净值和毛收益各算一个
- 最大回撤：净值相对历史高点的最大跌幅，写成正数，0.20 表示 20%
- 超额最大回撤：把超额收益当成一条净值再算最大回撤
- 年化单边换手：样本内单边换手之和，除以样本年数
- 主动胜率：\(a > 0\) 的期数占比

## 目录

```text
src/index_enhancement/
  cli.py                      命令行
  reporting.py                文本报告和 CSV
  data/synthetic.py           合成行情
  data/adapters.py            真实数据的空接口
  factors/                    标准化、中性化、多因子和残差动量
  portfolio/                  收缩协方差、跟踪误差、约束投影
  backtest/                   调仓、漂移、成本和指标
  strategies/csi300.py        沪深300多因子
  strategies/csi1000.py       中证1000多因子
  strategies/residual_momentum.py
tests/                        因子、约束、回测、无未来函数、三条策略的差别
```

## 测试

`pytest` 覆盖这些容易算错的地方：截面 z-score 与行业、市值中性化；12-1 窗口不包含当月、也不读未来；残差动量在 `skip=1` 时忽略当月；权重和为 1、只做多、个股和行业上限、跟踪误差上限；纯市值分数在市值中性后回到基准；回测用下一期收益、权重会漂移、成本按单边换手扣除；策略权重不随未来行情改变；残差动量不看盈利和净资产，多因子会看；合成数据可复现，并且 EP 溢价的符号是正的。

## English quickstart

Educational, simulation-only CSI index enhancement. Three strategies share one backtest and one constraint engine:

1. **CSI 300 multi-factor** — value and quality tilted, 4.5% ex-ante tracking-error cap, 1% active-name cap, 2% industry cap.
2. **CSI 1000 multi-factor** — same factors, momentum tilted, wider risk budget, smaller-cap benchmark.
3. **Industry-neutral residual momentum** — summed residuals after industry and size, not EP/BP/ROE/low-vol. Defaults to the CSI 1000 benchmark so it sits next to strategy 2.

No broker, no market-data vendor, no credentials. The generator plants small characteristic premia, so a positive information ratio on the default seed only shows that the signal matches the synthetic process.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m index_enhancement --strategy all --seed 42
```

The seed-42 table in the Chinese section is the full default run (monthly, 15 bps one-way, 2017-01 through 2024-12). Read excess return, tracking error, and information ratio. The absolute return level is the simulator's drift, not a historical index result, and not a live or audited track record.

## License

MIT. See [LICENSE](LICENSE).
