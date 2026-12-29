# EVA 单臂视觉取放

[进入实验室](https://jiahaozheng406.github.io/EVA-oss/experiments/) · [手绘拼片](https://jiahaozheng406.github.io/EVA-oss/experiments/pick/index.html#sketch) · [移动目标](https://jiahaozheng406.github.io/EVA-oss/experiments/pick/index.html#jolt_late) · [吸附过载](https://jiahaozheng406.github.io/EVA-oss/experiments/pick/index.html#load_trip)

EVA 使用原装配体的七个网格、六个转动关节和三吸盘工具。在 MuJoCo 中，机械臂依据相机图像选择物体、计算可吸附区域、抬升、旋转并放置。工具参数、物体质量、密封与脱落条件是仿真假设。所有命令只在本地模拟器执行。

## 先看一个对照

打开“移动目标”，看目标在手臂接近期间发生位移。并排比较首次测量和接近后的复测，观察吸点、各轴角度、动作耗时和最终误差。切换到“吸附过载”可以查看吸附失败的轨迹。展示页顶部可返回样例库。

网页按需加载 106 个场景、451 条回放。带“浏览器推理”的记录可在浏览器内重新运行 ONNX，并在修改关节观测后检查模型输出。输入来自同一次记录。关节修改只影响当前推理结果，原轨迹保持不变。要运行新的物理轨迹、手绘轮廓或训练模型，请启动本地实验台。

## 在本地运行

以下命令在仓库根目录执行。在 Windows 上使用 Python 3.10 和 PowerShell。Linux 可使用等价的环境变量和 Python 路径，图像渲染需要可用的 OpenGL 上下文。

```powershell
py -3.10 -m venv .venv
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m pip install -r requirements/eva-pick.txt
.\.venv\Scripts\python.exe -B -m eva_pick.live
```

可直接运行根目录的 `启动EVA六轴自主取放.cmd`。服务只绑定本机回环地址，无需连接控制器。关闭服务使用 Ctrl+C。训练任务独立运行，操作前确认本机资源充足。

## 核对与复现

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -B -m eva_pick.portable
.\.venv\Scripts\python.exe -B -m eva_pick.reproduce --one small_00
.\.venv\Scripts\python.exe -B -m eva_pick.audit --scope release
```

第一条检查运行 16 个场景与方法组合，重算状态、动作、物理轨迹和示范样本划分。加 `--all` 可逐一运行全部回放。第二条从保存的相机观测和关节数据重新计算拼片操作指令。渲染器与数值库差异可能影响严格逐帧比较。

第三条检查分发范围内的样本、权重和逐场记录，从逐场数据重算统计并与公开表格对照。它单列未随包提供的原始归档数。旧协议保留采集时的源码摘要。查看器路径兼容与 YCB 来源链接有两处已登记的版本变化，校验只接受对应的固定版本，并单列命中次数。完整归档检查使用 `--scope all`，需要所有原始日志。

- [逐组指标](../../experiments/pick/summary.csv) 与 [同场统计](../../experiments/pick/metrics.json) 包含多次配对比较。多种方法共享相同的初始场景，不能把运行次数当作独立场景数。
- [场景与回放校验](../../experiments/pick/recordings.json) 记录每条轨迹的内容摘要。[模型校验](../../experiments/pick/validated_models.json) 记录训练轮次、选模结果和 ONNX 导出误差。
- [训练样本](../../experiments/pick/dataset) 和 [多物体样本](../../experiments/pick/pairs) 含策略训练与验证所用张量。归档保留了逐次结果和部分原始相机、关节记录。完整的逐帧传感器日志不随分支分发。
- [技术来源与数据说明](../../experiments/pick/sources.json) 列出方法来源与几何近似。示范数据由本项目生成。

## 训练一个新模型

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m pip install -r requirements/eva-pick-training.txt
.\.venv\Scripts\python.exe -B -m eva_pick.refit --device cpu --models act_fk --seeds 31 --tag newrun --epochs 80 --batch 224
```

每次训练使用一个未占用的 `--tag`，结果写入 `experiments/pick/models/<tag>`。也可在本地界面选择模型与数据集。主策略采用针对 EVA 关键帧训练的 ACT 变体，利用视觉、几何特征、关节观测和操作阶段预测六轴目标与吸附信号。运动控制层执行插值、约束检查和反馈修正。几何规划、第六轴学习加逆解和六轴策略使用不同的决策方式，比较时应选相同的物体与起始条件。
