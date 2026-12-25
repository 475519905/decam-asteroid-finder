# decam-asteroid-finder

[English](README.md) · [在 Colab 里打开](https://colab.research.google.com/github/475519905/decam-asteroid-finder/blob/main/notebooks/asteroid_finder.ipynb)

填一片天区，它就会找出这片天区的公开望远镜图像，在里面搜索小行星，并告诉你哪些是已知的。图像来自智利一台 4 米望远镜上的暗能量相机（DECam，5.7 亿像素）。

```bash
asteroid-finder run --ra 15.2 --dec 0 --radius 0.2 --out results
```

## 快速开始

**在浏览器里用。** 打开 [Colab 笔记本](https://colab.research.google.com/github/475519905/decam-asteroid-finder/blob/main/notebooks/asteroid_finder.ipynb)，选 GPU 运行时，填上赤经和赤纬，从上到下运行。

**装在自己电脑上**（需要 Python 3.10 或更高版本）：

```bash
pip install "decam-asteroid-finder[gpu] @ git+https://github.com/475519905/decam-asteroid-finder"
```

先看这片天区有哪些数据，这一步不下载图像：

```bash
asteroid-finder fields --ra 15.2 --dec 0 --radius 0.2
```

然后用 `run` 搜索。`--choice N` 选用列出的某个日期范围，不填就用最好的那个。赤经赤纬可以填度数，也可以填 `01:00:48` / `00:34:12`。负数要写成 `--dec=-1.3`。

### 怎么选天区

- 离黄道 15° 以内，小行星都集中在那里。
- 避开银河。恒星太密会盖住暗的目标，处理也慢。
- 一周之内至少要有三个晚上的数据，`fields` 会帮你检查。
- 半径先用 0.2° 到 0.3°。面积越大，下载越多、时间越长：半径 0.2°、四个晚上，大约下载 2 GB，在 Colab 的 T4 上用半小时左右。

### 要不要 GPU

| `--method` | 需要 | 能找到 |
|---|---|---|
| `stack` | NVIDIA 显卡（Colab 的 T4 就行） | 单张图像里看不见的暗小行星，从主带到木星特洛伊 |
| `catalog` | 任何电脑 | 单张图像里看得见的目标，包括移动很快的 |
| `both` | 显卡 | 以上全部；检测到显卡时默认用这个 |

## 会得到什么

输出文件夹里有 `summary.md`、`candidates.csv`、`candidates.json`（轨道和每个测量位置）、`detections_*.csv`（单个晚上里看起来在动的全部目标），以及每个非已知目标的图片。每个目标有一个状态：

| 状态 | 意思 |
|---|---|
| `known` | 目录里已有的小行星或彗星 |
| `possible` | 可能是某个轨道还不准的已知天体 |
| `reported` | 已经有人报给小行星中心（MPC），但还没有编号 |
| `unmatched` | 查过的目录里都没有 |
| `unchecked` | 有目录没响应，稍后运行 `asteroid-finder check results` 重查 |
| `rejected` | 回到图像里没能清楚地找到，多半是噪声 |

## 实测

赤经 15.2、赤纬 0、半径 0.2°（就是上面的示例），2021 年 12 月的四个晚上：13 个已知天体，6 个别人已经上报过，8 个可能已知，1 个当作噪声排除，没有未匹配的目标。目录会更新，你跑出来的数量可能差几个。

赤经 209.83、赤纬 −19.42、半径 0.2°，2015 年 3 月的三个晚上：找到并认出 10 个已知天体，5 个候选被当作噪声排除，没有未匹配的目标。

第三片天区有四个晚上的数据，JPL 目录中有 8 个天体至少三个晚上都在范围内。亮于 22.5 等的 7 个全部找到并认出；剩下 1 个更暗，轨道也不准，被列为 `possible`。

## 原理

1. **找数据。** 向 NOIRLab 数据库查询一周之内的几个晚上，只下载覆盖这片天区的相机芯片。小行星每天大约移动四分之一度，所以搜索范围会逐晚跟着移动。
2. **逐晚搜索。** `catalog` 在每张图像里找光点，把沿直线移动的连起来。`stack` 把每种可能的速度和方向都试一遍：按这个运动平移图像再相加，暗的移动目标会越叠越亮，恒星则被抵消。
3. **跨夜关联。** 把三个以上晚上的目标组合起来，只留下符合同一条绕日轨道的。
4. **测量。** 回到原图，测出每一晚的精确位置。碰巧排成一线的噪声过不了这一关。
5. **比对。** 依次查 JPL 小天体数据库（运动相近的天体会连同它公布的位置误差一起比较）、MPC 的查询工具，以及 MPC 收集的未认领观测（Isolated Tracklet File）。

## 上报之前

**`unmatched` 不等于“发现”。** 很多团队拍到了却没有上报，这种情况任何公开目录都查不出来。算不算发现、归谁，只有 MPC 能认定。

- 先看图片。真正的目标每一晚都在正中间，是一个圆点或一小段短线。
- 优先看四个晚上以上都出现的目标。只有三个晚上时，仍会混进一些错误的组合。
- **存档数据有单独的规定。** 用公开存档数据测量并上报的人，MPC 要求先通过核实。请先读最新的 [MPC 文档](https://docs.minorplanetcenter.net/mpc-ops-docs/) 并联系他们。不要批量发送没核对过的结果，那些都要靠人处理。
- `asteroid-finder ades results C0007 --trksub ABC001` 会生成 MPC 的 ADES 格式报告草稿，姓名留给你自己填。这个工具不会替你提交任何东西。

## 局限

- 只支持暗能量相机的数据。叠加搜索只覆盖主带到木星特洛伊的轨道；近地小行星要在单张图像里看得见才能找到；比木星更远的天体移动太慢，不在搜索范围内。
- 轨道只来自几天的数据，够用来辨认目标，不够预报明年的位置。
- 图像如果是很多年前的，JPL 的区域查询经常不响应。这时 MPC 仍能认出已知天体，但其余目标会停在 `unchecked`。用近几年的图像效果最好。
- 星等是近似值（误差约 0.2 等）。

## 开发

```bash
pip install -e ".[test]"
pytest
```

测试会在人造图像里放一颗小行星，检查程序能不能找到它，不需要联网。

## 致谢

本工具使用 NSF NOIRLab 的 [Astro Data Archive](https://astroarchive.noirlab.edu/) 数据，以及 [小行星中心](https://minorplanetcenter.net/) 和 [JPL](https://ssd.jpl.nasa.gov/) 的服务，与这些机构没有隶属关系。发表结果时，请写上 `summary.md` 里的观测项目编号，并遵守 [NOIRLab 的致谢要求](https://noirlab.edu/science/about/scientific-acknowledgments)。

MIT 许可证。
