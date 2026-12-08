# 3DRealCar 单车训练流程

本文的逐帧图解和训练读数记录了当时采用的 H6 首例。后续单车实例掩码、复核轮次及文件入口以[单车直接重建](README.md)和[实拍验收](../evaluation/README.md)为准。

白色哈弗 H6 的核心流程是**语义识别 → 本车掩码 → 点云与高斯初始化 → 高斯训练**。输入是一组环绕拍摄的彩色照片、配对实测深度（合称 RGB-D），以及各帧的相机内参与位姿。输出是一组能从新角度渲染车身的三维高斯。项目用 `gs.pth` 保存训练权重，也可将终版导出成 SuperSplat 能打开的 PLY。[H6 终版 PLY](../../../../outputs/vehiclegs/supersplat/SUV_哈弗H6_20240705_161343/04_终版_SuperSplat_SUV_哈弗H6.ply) · [全部 20 辆车的分步照片与 PLY](../../../../outputs/vehiclegs/supersplat/车型索引.md)

![白色哈弗 H6 从语义候选、本车掩码、点云初始化到终版高斯的四步总览](figures/3DRealCar/overview.png)

查看单车时先打开该车的目录。`01_语义识别/` 与 `02_掩码照片/` 按相同训练帧号保存图像，各自的 `00-` 对照图可先看三个方位。两个 PLY 直接放在车目录中，`03_` 是抽样前的完整融合点云，`04_` 是选定的终版高斯。两者都可拖入 SuperSplat。`05_终版渲染对比/` 保存三张留出照片的原始实拍、同相机终版渲染和并排对照。[H6 语义照片](../../../../outputs/vehiclegs/supersplat/SUV_哈弗H6_20240705_161343/01_语义识别/00-语义对照.jpg) · [H6 掩码照片](../../../../outputs/vehiclegs/supersplat/SUV_哈弗H6_20240705_161343/02_掩码照片/00-掩码对照.jpg) · [H6 初始化点云 PLY](../../../../outputs/vehiclegs/supersplat/SUV_哈弗H6_20240705_161343/03_初始化点云_SUV_哈弗H6.ply) · [H6 终版与三张实拍对照](../../../../outputs/vehiclegs/supersplat/SUV_哈弗H6_20240705_161343/05_终版渲染对比/00-三帧对照.jpg)

## 四步看懂 H6 的训练

### 1. 用语义识别找出乘用车像素

训练帧 `00889` 中，近处是要重建的 H6，左后方还有一辆白车。将准备阶段保存的同一张 RGB 照片送入本地 Mask2Former，取其语义预测中属于 `Car`（原生类别 ID 55）的像素。这一步回答像素属于什么类别，两辆车都进入候选。图中绿色为本次用原权重和原推理函数重新算出的 114,758 个候选像素。H6 与 ME 的输入准备使用同一份模型权重，图像缩放和下游用途各有区别。[训练帧数据](../../../../outputs/vehiclegs/2024_07_05_16_13_43_SUV_哈弗H6/训练输入/views/00889.npz) · [与 ME 的模型核对](3DRealCar单车训练流程_QnA.md)

![帧 00889 的实拍与语义候选，左后方邻车和近处 H6 均被归为 Car](figures/3DRealCar/01_semantics.png)

### 2. 用掩码保留这辆 H6

用车头训练帧 `00386` 的官方部件轮廓和轮廓内有效深度估计 H6 的三维位置。在其他训练照片上，用该位置附近的深度支撑选择候选连通区域。准备程序先融合这些区域中的观测，再把车体范围和多视角支持的表面投回各张照片，修正轮廓并复查点云。因此，掩码与点云在准备阶段会相互校正。[锚帧与训练划分](../../../../outputs/vehiclegs/2024_07_05_16_13_43_SUV_哈弗H6/训练输入/capture.json) · [前景与几何处理](data.py)

下图的黑白掩码直接读取 `训练输入/views/00889.npz` 中保存的 `mask`。与上一步逐像素比较，最终保留 111,478 个前景像素，剔除 3,280 个，其中包括左后方邻车。白色区域定义本车的颜色和轮廓监督，其中带有效深度的 102,266 个像素还可提供测距约束。

![同帧语义候选、保存的二值掩码与抠出的 H6，局部放大显示邻车已被剔除](figures/3DRealCar/02_mask.png)

### 3. 融合多视角深度并初始化高斯

每帧的内参给出前景像素对应的相机射线，沿光轴的实测深度确定射线上的三维位置，位姿把各相机的点带到共同坐标系。程序把训练侧的可见表面与多张轮廓交叉核对，再用车体中心和车头方向建立米制车体坐标，X 为横向，正 Y 向车头，正 Z 向上。H6 的 `points.npz` 保存 567,889 个融合点，每个点含三维位置和实拍颜色。[融合点云](../../../../outputs/vehiclegs/2024_07_05_16_13_43_SUV_哈弗H6/训练输入/points.npz)

训练入口将空间划成小格，优先从不同格中抽取表面点，按本车预算选出 43,000 个高斯中心。观测颜色初始化球谐颜色的常数项，邻近点距离决定初始尺度。图左为保存的融合点云，图右为使用同一份点云、预算及训练记录中的随机种子 `20261203` 重建的第 0 步中心。两图的观察方向、比例和单位相同。[初始化函数](train.py) · [终版训练记录](../../../../outputs/vehiclegs/2024_07_05_16_13_43_SUV_哈弗H6/历史实验/通用配方/direct/training.json)

![来自后方、前方和侧面的前景深度，以及同尺度下融合点云与初始高斯中心的对照](figures/3DRealCar/03_initialization.png)

### 4. 在训练相机下拟合颜色、轮廓和深度

每一步选取一个训练视角，在该相机下渲染颜色、不透明度和沿光轴的预期深度，与实拍前景、轮廓和有效深度比较。优化器更新高斯的中心、尺度、旋转、不透明度和随观察方向变化的球谐颜色系数。训练前期将部分低贡献高斯重新分配到投影梯度较大的位置，总数保持在预算内。本次复核选定 H6 的 `balanced_silhouette` 配方，它在拟合前景外观的同时约束轮廓外残留的不透明度。终版使用 212 个训练视角，共优化 20,352 步。[拟合实现](train.py) · [选用记录](../../../../outputs/vehiclegs/generalization/results.json)

下图每行使用同一台相机。左列是实拍前景，中列用重建的第 0 步参数渲染，右列从导出的终版 PLY 回读并渲染。上排 `00889` 参加训练，下排 `00666` 独立留出。两帧的 PLY 与原始权重分别渲染，RGB 和不透明度逐像素比较的最大绝对差均为 0。留出帧仍能看见尾部和车轮的外观误差，前景峰值信噪比（PSNR，越高越接近实拍）为 19.10 dB。[留出帧原始对照](../../../../outputs/vehiclegs/2024_07_05_16_13_43_SUV_哈弗H6/历史实验/通用配方/evaluation/00666.jpg) · [H6 终版 PLY](../../../../outputs/vehiclegs/supersplat/SUV_哈弗H6_20240705_161343/04_终版_SuperSplat_SUV_哈弗H6.ply)

![同一训练视角和独立留出视角的实拍、第 0 步与第 20,352 步渲染对照](figures/3DRealCar/04_training.png)

## 准备容器与数据

在算力机宿主机运行 `nvidia-smi` 选一张空闲 GPU。下面假设选择物理 GPU 1，容器只看到这一张卡，后续命令均用 `--gpu 0`。已有的 `roadscenegs_dev` 容器可能看不到启动后才挂载的数据盘。以下命令显式只读挂载 3DRealCar 数据和两份验收参考库，训练产物写入可写的项目目录。

```bash
cd /home/sil/workspace/RoadSceneGS
host_gpu=1
docker run --rm -it --gpus "device=$host_gpu" --ipc=host --user sil \
  --mount "type=bind,src=$PWD,dst=/workspace/RoadSceneGS" \
  --mount type=bind,src=/mnt/data-seagate/3DRealCar_Dataset,dst=/mnt/data-seagate/3DRealCar_Dataset,readonly \
  --mount type=bind,src=/data/realcar3d,dst=/data/realcar3d,readonly \
  --mount type=bind,src=/data/vehicle_assets,dst=/data/vehicle_assets,readonly \
  --workdir /workspace/RoadSceneGS --entrypoint /bin/bash roadscenegs:cuda12.4-cudss0.8.0.10
```

在容器的项目根目录进入 Pixi 环境。

```bash
pixi shell --as-is
```

在打开的 Pixi shell 中执行以下各节。采集键由分卷名和完整采集目录名组成。选择工作根后，程序按完整采集键建立或定位单车目录。

```bash
cd /workspace/RoadSceneGS/submodules/VehicleGS
dataset=/mnt/data-seagate/3DRealCar_Dataset
capture_key=0-200/2024_07_05_16_13_43
work=/workspace/RoadSceneGS/outputs/vehiclegs_repro
case_dir="$work/2024_07_05_16_13_43_SUV_哈弗H6"

ls "$dataset/0-200.zip" "$dataset/3DRealCar_Segment_Dataset.zip" \
  "$dataset/annotation2000.xlsx" ../../local_assets/semantics/Mask2Former-Swin-L-Mapillary/model.safetensors
```

这四项分别提供 H6 的原始采集、官方部件标注、来源车型记录和乘用车前景分割模型。程序直接读取 ZIP 内的文件。同车 HUGSIM 权重在实拍验收时才读取。

## 选定车头帧与留出照片

程序在 `0-200.zip` 的采集目录内按帧号配对 `frame_<帧号>.jpg`、`frame_<帧号>.json` 和 `depth_<帧号>.png`，分别取得彩色照片、相机内参与位姿、毫米深度。存在同帧 `conf_<帧号>.png` 时，置信度图也参与有效深度筛选。官方分割包另存了标注对应的原照片，程序先核对照片内容，再把非背景的部件标签合成整车前景轮廓。[采集与划分实现](data.py)

H6 选用 `00386` 作车头训练帧。它的官方轮廓和轮廓内的深度用于定位目标车辆，从前方拍摄的相机位置用于确定车头朝向。`00476`、`00573`、`00666` 三张另作验收。每张留出照片及其在**已配对序列**中前后各两张都从训练侧排除。例如 `00476` 的四张相邻照片为 `00465`、`00471`、`00482`、`00488`。2026-12-03 首例的 227 张配对照片由 212 张实际训练照片、3 张验收照片和 12 张隔离邻帧组成。[首例划分清单](../../../../outputs/vehiclegs/2024_07_05_16_13_43_SUV_哈弗H6/训练输入/capture.json)

## 从原始采集训练 H6

单车入口先把每帧 RGB、二值掩码、米制深度和相机保存到 `训练输入/views/`，把融合点及其颜色保存到 `训练输入/points.npz`，再拟合高斯并写入本车的待复核轮次。下面显式指定 H6 终版采用的 `balanced_silhouette`。命令行的默认配方是 `baseline`。H6 的 43,000 点预算取自同车已发布的压缩模型，便于同点数对照。训练另一辆乘用车时可省略 `--budget`，程序按估计的车体包围盒表面积分配，上限为 100,000 点。

```bash
python -m vehiclegs.reconstruction "$capture_key" \
  --dataset "$dataset" --output-root "$work" \
  --front-frame 00386 --holdout 00476 00573 00666 \
  --budget 43000 --recipe balanced_silhouette --gpu 0
```

训练返回待复核轮次路径。以下以空工作根的首轮为例。`模型/gs.pth` 是权重，`模型/asset.json` 记录坐标、尺寸和点数。图解所用的历史终版复用了首例保存的准备资料，训练记录中的 `prepared_manifest_sha256` 与该份 `capture.json` 的摘要一致。要使用与图解相同的输入，可直接按下文复用准备资料。[终版训练记录](../../../../outputs/vehiclegs/2024_07_05_16_13_43_SUV_哈弗H6/历史实验/通用配方/direct/training.json) · [准备清单](../../../../outputs/vehiclegs/2024_07_05_16_13_43_SUV_哈弗H6/训练输入/capture.json)

```bash
run="$case_dir/待复核/001_balanced_silhouette"
jq '{paired_rgbd_count, points, train: (.train | length), holdout: [.holdout[].frame_id],
     excluded_neighbors: (.split_excluded_neighbors | length)}' "$case_dir/训练输入/capture.json"
jq '{budget, gaussians, steps, training_views: (.training_frames | length)}' "$run/模型/training.json"
```

打开 `模型/training_views.jpg` 检查四个训练方位。左列绿线为训练轮廓、橙线为渲染轮廓，中列为实拍前景，右列为拟合结果。优先看车头方向、车轮和后视镜是否保留，以及邻车是否混入前景。[终版训练视角图](../../../../outputs/vehiclegs/2024_07_05_16_13_43_SUV_哈弗H6/历史实验/通用配方/direct/training_views.jpg)

## 用留出实拍验收，再检查下游放置

第一条命令从待复核轮次加载权重和绑定的训练输入，在原留出相机下渲染冻结权重。H6 在 `/data/vehicle_assets/dedup/inventory.json` 有唯一同车参考，因此程序也从 `/data/realcar3d/` 读取 HUGSIM 原始权重，并按 `/data/vehicle_assets/catalog.json` 定位同车压缩权重。两份参考共用训练视角估计的刚体配准。HUGSIM 原训练帧划分未知，这组对照衡量各份权重在相同相机下对实拍的重现效果。

第二条命令让 RoadSceneGS 加载本次候选，在缩放、旋转和平移后从三个方位核对轮廓和颜色。

```bash
python -m vehiclegs.evaluation "$run" --gpu 0
python -m vehiclegs.evaluation.placement "$run/模型" --gpu 0
```

打开 `实拍验收/comparison.jpg`，按帧对照实拍与各模型。数值看 `实拍验收/metrics.json` 中的 `direct`。轮廓交并比（IoU）比较标注前景与渲染不透明度至少 0.5 的区域。前景峰值信噪比（PSNR，单位 dB）统计整个标注前景，漏渲染像素以黑色计入。深度指标是可信实测与有效渲染重叠前景内、沿相机光轴的绝对误差中位数，单位为米。可用 `compared_depth_pixels` 和 `depth_coverage_of_trusted` 核对比较的像素数及可信深度覆盖率。单车的每张留出照片都须同时达到三项门槛，具体定义见验收说明。[实拍验收方法](../evaluation/README.md)

```bash
jq '.per_frame | map_values(.direct | {iou, foreground_psnr_db, depth_median_abs_m, passed})' "$run/实拍验收/metrics.json"
jq '.all_frames_pass.direct' "$run/实拍验收/metrics.json"
jq '.passed' "$run/模型/placement.json"
```

下表使用 **H6 导出终版**在 2026-12-03 复核中的逐帧指标。该批复核把结果保存在 `evaluation/comparison.json` 的 `frames[].metrics.general` 中。上面的单车验收命令则将新运行的结果写入 `$run/实拍验收/metrics.json`。[终版逐帧指标](../../../../outputs/vehiclegs/2024_07_05_16_13_43_SUV_哈弗H6/历史实验/通用配方/evaluation/comparison.json) · [同帧实拍对照图](../../../../outputs/vehiclegs/2024_07_05_16_13_43_SUV_哈弗H6/历史实验/通用配方/evaluation/review.jpg)

| 留出帧 | 轮廓 IoU | 前景 PSNR（dB） | 深度绝对误差中位数（米） |
| --- | ---: | ---: | ---: |
| `00476` | 0.962 | 22.01 | 0.0485 |
| `00573` | 0.963 | 22.72 | 0.0491 |
| `00666` | 0.961 | 19.10 | 0.0399 |
| 单车验收门槛 | ≥ 0.90 | ≥ 23 | ≤ 0.10 |

三张照片的轮廓和深度都达标，前景 PSNR 都低于 23 dB，因此同时达到三项门槛的留出照片为 0/3。该终版通过 RoadSceneGS 放置检查，表明下游能按给定变换放置和渲染它。实验目录的候选元数据仍为 `eligible=false`。[终版放置结果](../../../../outputs/vehiclegs/2024_07_05_16_13_43_SUV_哈弗H6/历史实验/通用配方/direct/placement.json) · [终版候选元数据](../../../../outputs/vehiclegs/2024_07_05_16_13_43_SUV_哈弗H6/历史实验/通用配方/direct/asset.json)

## 复用准备资料重训

已有完整的训练输入时，可直接在同一车下拟合新配方。训练打印待复核目录，对其中的权重执行上一节的实拍验收。决定采用后运行 `python -m vehiclegs.evaluation "$run" --adopt`，可从车内 `模型/gs.pth` 打开采用版。

```bash
python -m vehiclegs.reconstruction.train "$case_dir/训练输入" \
  --budget 43000 --recipe foreground --gpu 0
```

## 换车与按车型训练

来源表能唯一确认的轿车、两厢车、旅行车、固定顶双门轿跑、敞篷车、SUV 和 MPV，可沿用 H6 的单锚帧入口。换成该车的采集键，重新选取有匹配官方部件图的车头训练帧和独立留出帧。车头须清楚可见，训练锚帧须在留出及邻帧的隔离范围之外。

货车、客车、作业车，以及需要多角度定位或补充轮廓的乘用车，使用逐车 `case.json`。其中 `capture_key`、`body_group`、`family` 标明采集、经复核的车身组和下游粗类。`anchor` 指定车头训练帧，`train_anchors` 可加入其他训练轮廓，`holdout` 至少列三张独立标注的实拍。缺少官方轮廓时，按原照片单独制作和复核二值 PNG，写入 `masks` 的帧号到相对路径映射，路径相对于 `case.json`。准备程序用训练轮廓和深度提示 Segment Anything 分割同车，使用本地 SAM ViT-B 权重，道路车辆另用同级的 Mask2Former 模型。[栏板货车案例清单](../../../../outputs/vehiclegs/2024_04_23_09_46_10_栏板货车/来源标注/case.json)

例如，用本工作区已有的栏板货车标注在复现目录下准备第二辆车。

```bash
truck_case="/workspace/RoadSceneGS/outputs/vehiclegs/2024_04_23_09_46_10_栏板货车/来源标注/case.json"
python -m vehiclegs.reconstruction.data "$truck_case" \
  --dataset "$dataset" --output-root "$work" --gpu 0
```

每个车身组选择一辆代表，把以下清单保存为 `$work/representatives.json`。程序按采集键定位各车的训练输入，把候选写到各车的待复核轮次。`budget` 为 `null` 时按该车估计尺寸计算预算。

```json
{
  "cases": [
    {"body_group": "suv", "capture_key": "0-200/2024_07_05_16_13_43", "family": "car", "budget": 43000},
    {"body_group": "truck", "capture_key": "400-600/2024_04_23_09_46_10", "family": "truck", "budget": null}
  ]
}
```

```bash
python -m vehiclegs.reconstruction.train --manifest "$work/representatives.json" \
  --groups suv truck --recipe balanced_silhouette --gpu 0
```

批量入口核对已完成权重的准备清单、训练帧、配方和点数后可复用 H6，并训练尚缺权重的代表。省略 `--groups` 会处理清单中的全部组。各车仍分别从各自返回的待复核轮次执行实拍验收与放置检查。
