# VehicleGS 车辆资产建库

VehicleGS 将 3DRealCar 每次环绕采集的实拍 RGB、测距深度和相机位姿独立拟合为一个车辆高斯资产。全库任务遍历所有分卷，包括与既有 110 个紧凑资产同源的采集。分类、实例掩码、训练、验收和登记均可在本地离线执行。

## 全量离线建库

在 RoadSceneGS 容器中只读挂载原始数据集，读写挂载资产库和项目。进入项目 Pixi 环境后，从 `submodules/VehicleGS` 运行以下命令。两张卡各处理一辆车，省略 `--capture` 时遍历全部采集。重复运行会核对本次来源、训练配置及已发布包并恢复进度。

```bash
python -m vehiclegs build --gpus 0 1
```

新采集先用原始 RGB 核对官方参考照片，将部件边界与实拍边缘对齐，再选择三个不同方向的留出视角，并隔离每个视角前后各两张配对图。程序用其余照片的跨帧特征估计相机轨迹，用训练侧实测深度确定米制尺度。官方部件图、本地语义模型、SAM 和多视角几何共同确定目标轮廓。对于仍有大块邻车粘连或主体缺失且能定位冲突区域的训练帧，程序记录帧号与依据，用保留帧重新生成掩码、点云和权重。[单车准备与训练](vehiclegs/reconstruction/README.md#自动采集的相机校正与训练帧排除)

对车身长轴的两端，使用已目视认可车辆的训练照片学习正反外观，记录按整车留一验证的结果、两端见证与本车分数。缺少可信正反证据时记录纵向符号待核。自动建库采用覆盖完整视幅的轮廓配方。既有 20 辆直接使用已认可的训练输入、留出划分及各自配方，分别从头拟合。 指定采集另有复核过的训练输入时，建库按完整采集键读取 `build/reviewed_inputs/<分卷>/<采集名>/review.json`，核对输入清单的来源及摘要后复用其轮廓、留出划分和配方。

每车目录 `/data/vehicle_assets/realcar3d/<采集名>/` 保存 `gs.pth`、`wlh.json`、`report.json`、`validation_views.json` 和 `comparison.jpg`。与既有资产同名或采集名跨卷重复时追加 `__分卷名`。单车报告给出采集键、训练帧、配置、坐标、权重绑定和放置结果。独立留出按原相机逐帧测量轮廓 IoU、前景 PSNR 和有效深度误差。自动生成的留出轮廓只作诊断。乘用车另做八方向回读，检查车身外的大块离体轮廓。通过适用的视角检查、朝向有证据、车型已映射且 ME 放置成功的资产登记在 `catalog.json` 的 `assets`，其余可回读资产登记在 `candidate_assets`。[实拍验收](vehiclegs/evaluation/README.md)

全库进度见资产库的 `build/summary.json`，指定采集的执行结果见 `build/selection.json`。全库结束后 `build/results.json` 按采集键汇总结果。每个采集键在 `build/records/` 下有单独的状态或失败原因，明细日志在 `build/logs/`。两卡临时文件位于同盘 `build/staging/`。资产回读、目录发布及清单登记完成后回收单车临时资料。

## 仓库架构

全量构建入口和紧凑发布位于 `vehiclegs/` 顶层。按指定车头、轮廓和留出帧单独训练可使用 `python -m vehiclegs.reconstruction`，交互复核使用 `python -m vehiclegs.evaluation`。20 辆已采用车辆的工作区保留逐帧掩码、初始化及高斯 PLY 和原相机实拍对照。[H6 四步训练图解](vehiclegs/reconstruction/3DRealCar单车训练流程.md) · [车辆索引](../../outputs/vehiclegs/车辆索引.md) · [全量构建](vehiclegs/build.py) · [紧凑发布](vehiclegs/compact.py)

- [dataset/](vehiclegs/dataset/README.md) 统一读取采集、相机、RGB-D 与部件标注，供判重、重建和验收共用。
- [selection/](vehiclegs/selection/README.md) 判断车型、尺寸、车漆和照明外观是否允许复用，输出代表资产或待建原因。
- [reconstruction/](vehiclegs/reconstruction/README.md) 从待建车辆的训练视角直接训练紧凑模型，向验收交付候选权重。
- [evaluation/](vehiclegs/evaluation/README.md) 用实拍留出视角检查外观、几何和朝向，并核对下游放置。
- [library/](vehiclegs/library/README.md) 读取已有代表，发布验收通过的车辆，供后续采集复用。
- [tests/](tests/) 保存采集读取、判重、重建、实拍验收和资产发布恢复的回归测试。

## 数据与产物

原始数据集位于 `/mnt/data-seagate/3DRealCar_Dataset/`，容器按同名路径只读挂载。正式资产库存放在 `/data/vehicle_assets/`，下游读取 `catalog.json`，3DRealCar 单车资产存放在 `realcar3d/<资产ID>/`。文中指向 `outputs/vehiclegs/` 的报告和清单需在有对应产物的 RoadSceneGS 工作区打开。训练工作根默认为项目的 `outputs/vehiclegs/`，每份采集归入“采集目录名_中文车型”的独立目录。哈弗 H6 对应 `2024_07_05_16_13_43_SUV_哈弗H6/`。来源 ZIP、训练输入、待复核轮次、采用权重及实拍结果可从同一入口定位。全库增量判重的记录保存在发布库内。[车辆索引](../../outputs/vehiclegs/车辆索引.md)

按实际车身形态各训练一辆时，工作根的 `representatives.json` 固定每组代表及点数预算。每辆车从本次采集的实拍 RGB-D 直接优化。已有同采集 HUGSIM 权重只用于冻结后的对照。首次对照覆盖 16 个车身组，SUV 复用首例哈弗 H6。每组的结果可在汇总中打开，查看冻结权重对应的实拍照片、指标和 RoadSceneGS 放置状态。[16 个车型的验收结果](../../outputs/vehiclegs/generalization/首轮汇总/车型验收汇总.md) · [训练方法](vehiclegs/reconstruction/README.md) · [验收方法](vehiclegs/evaluation/README.md) · [采集清单](../../outputs/vehiclegs/generalization/首轮汇总/representatives.json)

针对原留出视角中前景 PSNR 低于 19 dB 的车辆，单车开发对照和原相机复验保存在各车的 `历史实验/低分复验/`，跨车统计在 `generalization/低分复验/`。调查按漏渲染、轮廓边缘和车身内部定位误差，单列原来已达线的视角与正式发布指标。固定相机复验的逐车表提供每种车型对应的权重。[低分调查与定位](../../outputs/vehiclegs/generalization/低分复验/调查与优化.md) · [最终对照与逐车权重](../../outputs/vehiclegs/generalization/低分复验/固定相机复验.md)

后续实拍复核将东风垃圾车单列，另外补入一辆敞开栏板货车，现有代表覆盖 17 个车身组。通用训练对照另含三辆独立车辆，合计 20 辆、60 张检验照片。按整车查看黑白背景、车外杂影、薄结构和车身细节，再查同相机的指标与权重。[现行代表和独立采集](../../outputs/vehiclegs/representatives.json) · [车型与实拍验收](../../outputs/vehiclegs/generalization/车型与实拍验收.md)

公路自行车与骑手、摩托车与骑手、站姿行人的固定姿态权重发布在 `/data/vehicle_assets/road_users/`。两份骑手资产在来源网格的新视角通过验收，按 `two_wheels` 登记到根清单的 `assets`。站姿行人在三个实拍机位中通过两个，登记在 `candidate_assets`，限非商业用途。工作目录 `outputs/vehiclegs/road_users/` 保留制作记录。[发布权重、环绕视频与验收结果](/data/vehicle_assets/road_users/index.html) · [制作与验收方法](vehiclegs/reconstruction/README.md#独立骑手与行人资产)

## 历史增量判重工具

VehicleGS 在单车重建前判断现有资产能否代表这辆车。初始代表来自压缩库根目录的 `catalog.json`。程序读取其中 `source_dataset=3DRealCar` 且 `eligible=true` 的条目，以库内相对路径加载权重。登记已有车辆只需要压缩库。新候选来自 3DRealCar 采集 ZIP、部件分割 ZIP 和三份标注表。[数据集说明](https://github.com/LiAutoAD/3DRealCar_Dataset)

### 运行

在可见压缩库与数据集的 RoadSceneGS 容器中，进入项目 Pixi 环境和 `submodules/VehicleGS` 目录。下面的 GPU 编号是容器内编号。

```bash
python -m vehiclegs seed --gpu 0
python -m vehiclegs inventory --gpu 0 --dataset /mnt/data-seagate/3DRealCar_Dataset
python -m vehiclegs run --gpu 0 --dataset /mnt/data-seagate/3DRealCar_Dataset --capture 200-400/2024_04_13_10_42_08
```

`seed` 登记现有资产并保存渲染特征。`inventory` 先给全部采集归类。`run` 自动准备前两项，省略 `--capture` 会遍历全库。只做选择时，程序写入待构建记录。接入单车重建时，通过 `--builder` 指定实际构建命令，同一次遍历中的下一辆车即可与刚建好的资产比较。

```bash
python -m vehiclegs run --gpu 0 --dataset /mnt/data-seagate/3DRealCar_Dataset --builder /path/to/your-single-vehicle-builder
```

判重和重建均默认读取上述数据集路径。`--dataset` 可显式选择容器内的只读来源路径。如果已有容器看不到后挂载的硬盘，可在算力机的项目目录执行以下命令。示例将物理 GPU 1 暴露为容器内的 GPU 0。

```bash
cd /home/sil/workspace/RoadSceneGS
docker run --rm --gpus device=1 --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$PWD,dst=/workspace/RoadSceneGS" \
  --mount type=bind,src=/data/vehicle_assets,dst=/data/vehicle_assets \
  --mount type=bind,src=/mnt/data-seagate/3DRealCar_Dataset,dst=/mnt/data-seagate/3DRealCar_Dataset,readonly \
  -w /workspace/RoadSceneGS/submodules/VehicleGS --entrypoint /usr/local/bin/pixi \
  roadscenegs:cuda12.4-cudss0.8.0.10 run --as-is --frozen --manifest-path /workspace/RoadSceneGS/pixi.toml \
  python -m vehiclegs inventory --gpu 0 --dataset /mnt/data-seagate/3DRealCar_Dataset
```

### 判定依据

1. **身份与车身形态。** 新采集的键为“分卷名/完整目录名”。已有来源 ID 在整个数据集中精确且唯一地对应一个目录时直接复用。原始车型标签随采集保留。先依据标注、车型信息和照片复核决定实际车身组。轿车、两厢车、旅行车、固定顶双门轿跑、敞篷车、SUV、MPV、厢式车、皮卡、普通货车、垃圾车和客车等分别比较。原标注中的电动和运动属性可与车身组并存。特殊车辆可按叉车、压路机、装载机等外形归组，仍无法确认的车辆独立进入构建。
2. **米制尺寸。** 所有尺寸数组依次为宽、长、高。压缩资产使用 `visible_geometry.dimensions_wlh_m`。新车先核对分割标注与对应原照片，再用相机内参、姿态和毫米深度将车辆表面投回同一米制坐标系。有足够环绕观测时，最多取 48 帧深度，用多张前景掩码约束车体，排除近地面点对水平范围的干扰。两个交错的环绕子集用于估计尺寸波动，标注轮廓用于检查包围盒漏掉的车体。环绕深度不足时，使用已标注视角的深度与轮廓包络交叉核对。尺寸差加上估计的不确定量后，宽、高均在 0.15 米以内且长在 0.30 米以内才继续。尺寸证据不足会保留车辆。这些尺寸是可见主体的估计值。
3. **轮廓、结构和主色。** 库内每个资产保存 72 个标准视角的前景特征。对尺寸合格的资产，按候选照片的实际相机距离、内参、方向和滚转角渲染 RGB 和前景透明度。照片和渲染图使用相同的等比裁剪。逐视角比较轮廓交并比、前景亮度梯度特征的余弦相似度、车身中部 CIELab 颜色直方图的 Bhattacharyya 系数，门槛分别为 0.85、0.90 和 0.90。至少两个可比视角的方位相隔 50°，各可比视角均须通过。前后朝向的两个假设分别在全部视角上检验。多个资产都通过时，依次优先考虑三轴中最大的相对容差占比、平均外观相似度、资产 ID。

在库内 `dedup/body_groups.json` 可补充人工确认。新候选用完整采集键，初始资产用 `asset/<资产ID>`。值使用清单中的车身组名，也可用 JSON 的 `null` 将该车恢复为待定。下一次运行生效。已有独立资产确认类别后立即参与该组比较。[随代码发布的照片复核结果](vehiclegs/body_review.json)

### 构建程序接口与恢复

VehicleGS 负责选择、调用和发布。训练方法及单车重建质量验收由 `--builder` 指向的程序负责。程序收到两个位置参数，依次为请求 JSON 的绝对路径和空的资产输出目录。请求给出原始 ZIP 的路径、车内文件前缀 `prefix`、完整采集键、原始标注、车身组和可用的分割包路径。程序可以直接在 ZIP 中读取这个前缀。

构建成功时，在输出目录写入 `gs.pth` 和 `asset.json`，再以状态码零退出。`gs.pth` 使用发布库的九字段高斯参数与保存步数格式。`asset.json` 提供 `eligible=true`、库协议的粗类 `family`、整数点数 `gaussians` 和上限 `budget`、`sh_degree=3`、`sh_coordinate_frame="asset_native"`、米制刚体矩阵 `native_to_me_object`、`visible_geometry.dimensions_wlh_m` 和 `checkpoint="gs.pth"`。如果提供 `files`，各文件路径须相对于这个输出目录。粗类供现有资产消费者使用，细车身组来自预分类。

程序重新加载权重，检查点数、张量形状和有限值、球谐布局、坐标变换和尺寸，渲染标准视角并回读特征，随后原子更新根清单。新资产使用 `realcar3d/<分卷>--<完整目录>/`。发布中断时，下次启动先完成已验收的发布。单写入锁保证同时启动的遍历也按成功入库顺序比较。构建器报错或输出损坏会写入失败记录，继续处理其他候选，本轮最终返回非零状态。重跑时可重试失败项。

库内 `dedup/representatives.json` 列出已成功构建的代表，`dedup/inventory.json` 保存全部采集与类别来源。`dedup/decisions/<分卷>/<完整目录>.json` 保存每辆车的结果。状态 `known` 表示已知采集，`similar` 给出复用的资产及逐视角分数，`needs_build` 表示留待构建，`built` 和 `failed` 分别表示本次发布成功或处理失败。只有已发布资产可以作为代表，复用记录始终直接指向该资产。

### 验证

在上述环境运行 `python -m pytest -q -ra tests`。缺少可用的 CUDA GPU 或本地资产清单 `/data/vehicle_assets/catalog.json` 时，pytest 会跳过建库端到端用例并显示原因。该用例从正式库只读加载真实压缩权重，在临时库中生成已知尺度的 RGB-D 对照，验证构建子进程、发布、下一辆车的照片判重、损坏权重拒收、失败重试和发布中断恢复。[建库决策记录](README_QnA.md)
