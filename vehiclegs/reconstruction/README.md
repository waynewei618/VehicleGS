# 单车直接重建

从一个 3DRealCar 采集的环绕实拍、相机位姿和深度直接训练紧凑高斯模型。按车型批量重建时，每组指定一辆代表，训练侧通过该车的多个轮廓定位目标，可处理乘用车、长车体及作业车辆。首例哈弗 H6 使用乘用车单锚点入口，既有权重可直接参与同协议实拍验收。

## 运行

训练容器要能读取数据集。要比较 HUGSIM，还需读取原始与正式压缩模型。若现有容器看不到后挂载的源盘，可在算力机项目根目录新开一次性容器，下例把一张空闲物理卡映射为容器内的卡 0。

```bash
docker run --rm -it --gpus device=1 --ipc=host --user sil \
  --mount "type=bind,src=$PWD,dst=/workspace/RoadSceneGS" \
  --mount type=bind,src=/mnt/data-seagate/3DRealCar_Dataset,dst=/mnt/data-seagate/3DRealCar_Dataset,readonly \
  --mount type=bind,src=/data/realcar3d,dst=/data/realcar3d,readonly \
  --mount type=bind,src=/data/vehicle_assets,dst=/data/vehicle_assets,readonly \
  -w /workspace/RoadSceneGS --entrypoint /bin/bash roadscenegs:cuda12.4-cudss0.8.0.10
```

在 `/workspace/RoadSceneGS` 进入 `pixi shell --as-is`，再切到 `submodules/VehicleGS`。设置本车工作路径，GPU 编号按当前容器可见设备填写。

### 按车身组准备与训练

批次清单 `representatives.json` 的 `cases` 为每个细车身组指定完整采集键、点数预算、下游粗类和同采集参考资产 ID。存在同车已发布紧凑模型时使用其点数预算，其他车型按实测车体包络表面积确定预算，上限 100,000 点。真实车型在 `body_group` 中保存。缺少对应 ME 语义的车型使用 `family: null`。

每辆车的 `case.json` 给出车头训练帧 `anchor`、训练轮廓帧 `train_anchors`、独立验收帧 `holdout`。轮廓来自与原照片匹配的官方部件图，或 `masks` 中按帧号绑定的相对路径二值 PNG。缺官方标注时，在该帧原照片上用提示框、正负点生成轮廓，再核查车轮、透明面、附件及邻近物体边界。每辆车至少保留三张独立验收照片，选帧时核对目标可见范围与拍摄方向。每张留出照片及其前后各两张配对帧从训练排除。

下面以首批清单中的东风垃圾车为例，历史清单为这辆车保留了原组名 `truck`。准备阶段读取本地 Segment Anything ViT-B 权重 `local_assets/semantics/SAM-ViT-B/sam_vit_b_01ec64.pth`。道路车辆还使用同级目录 `Mask2Former-Swin-L-Mapillary/` 的语义模型，约束停车场相邻车辆、墙柱和地面引起的轮廓漂移。训练视角和留出资料回读通过后写出 `prepared/`。已有完整准备结果时直接执行训练命令。省略 `--groups` 可依次训练清单中的各组，已完成且与准备资料一致的模型会复用。

```bash
work=/workspace/RoadSceneGS/outputs/vehiclegs
case_dir="$work/0-200/2024_07_01_14_11_39"
python -m vehiclegs.reconstruction.data "$case_dir/case.json" --output "$case_dir/prepared" --gpu 0
python -m vehiclegs.reconstruction.train --manifest "$work/representatives.json" --groups truck --gpu 0
```

### 复现 H6 首例

```bash
case_dir=/workspace/RoadSceneGS/outputs/vehiclegs/0-200/2024_07_05_16_13_43
python -m vehiclegs.reconstruction 0-200/2024_07_05_16_13_43 \
  --dataset /mnt/data-seagate/3DRealCar_Dataset --output "$case_dir" \
  --front-frame 00386 --holdout 00476 00573 00666 --budget 43000 --gpu 0
```

`--front-frame` 指向有官方部件标注、从前方看得清格栅与车灯的照片，用于确定目标及车头朝向。`--holdout` 指定有官方标注的独立评估照片；每个留出视角在 RGB 序列中的前后各两张也从训练排除。H6 的 43,000 点预算取自同车已发布压缩权重。普通训练可省略预算，程序按车体包围盒表面积分配点数，上限 100,000。

## 从实拍到权重

1. **对齐观测并提取前景。** 按实际文件配对照片、相机和毫米深度，将深度转换为米。有置信度图时过滤无效回波。按车型准备时，先用训练轮廓内的有效深度定位目标。在邻近训练照片间，用光流移动已确认的轮廓，并将实测表面投回新视角，两者共同提示 Segment Anything 选出同一车辆。长车的搜索范围随多个视角中的实测支撑估计。H6 首例使用本地 Mask2Former 的乘用车类别，按前方标注和深度支撑确定实例。
2. **建立米制车体坐标。** 融合训练前景的颜色与实测深度，用训练锚识别车体所在的连通点集。多方向的训练轮廓补充玻璃、深色车顶等缺少测深的表面边界。近拍时先对包围盒的边做近裁面求交，再投回照片，保留相机前方可见的完整部分。最终连通实测点决定水平中心和宽长，训练轮廓和实测点共同约束车顶。车底使用实测低点，周边深度足以拟合地面时再限制最大下探范围。相机和点云随中心一同变换，程序检查变换前后相机坐标与像素投影的一致性。正面训练照片确定车头；叉车还利用前叉与车尾的相对拍摄方向确定纵轴。车体坐标为 X 横向、正 Y 向前、正 Z 向上，宽、长、高均为米制观测估计。
3. **固定点数优化。** 从有多视角支撑的彩色点初始化高斯，在训练相机下渲染颜色、透明度和期望相机轴深度，优化位置、尺度、旋转、不透明度和三阶球谐颜色。优化同时考虑前景颜色和局部结构，将贡献较低的高斯重新分配到训练图像梯度较大的区域，总点数受预算约束。训练只读取训练视角。权重和实拍质量验收分开保存。

`prepared/capture.json` 记录训练与留出帧、排除邻帧、尺寸和坐标变换。`direct/gs.pth` 是九字段权重，`direct/asset.json` 是候选元数据，`direct/training.json` 保存训练帧、步数、点数、耗时、PyTorch 峰值显存分配量和损失。另存四个方位的训练视角对照图，便于在冻结权重前检查掩码、车头和细节。元数据分别保存输入 RGB-D 估计的尺寸，以及训练后渲染深度回投所得的可见主体尺寸。已生成 `prepared/` 时，可从这里开始针对同一组数据独立训练，并为模型指定新的空输出目录。

```bash
python -m vehiclegs.reconstruction.train "$case_dir/prepared" \
  --output "$case_dir/direct" --budget 43000 --gpu 0
```

同车 HUGSIM 对照及 RoadSceneGS 放置检查见[实拍验收](../evaluation/README.md)。

### 低分车辆的定向重训

原模型任一留出视角的完整前景 PSNR 低于 19 dB 时，可为该车单独拟合候选。开发案例的 `reserved_holdout` 保存原正式帧号，`holdout` 保存独立标注的开发帧号。准备阶段先从可用配对序列中排除两组帧及其各自前后两帧，再传播训练轮廓、融合训练点云。训练配方在开发实拍上比较，选定后以原正式划分重训。每次运行需使用单独的输出目录。[冻结的逐车选择及开发指标](../../../../outputs/vehiclegs/psnr19/selection.json)

`--recipe foreground` 在原有颜色、局部结构、轮廓和深度损失上，增加完整轮廓内的黑底 RGB 均方误差，并对亮前景漏渲染提供透明度梯度。`--recipe aligned` 在此基础上，用有可信深度的训练角点建立跨相机双向光流对应，估计受米制位置与旋转先验约束的训练相机修正。留出一部分训练特征检验重投影残差，渲染验收照片时使用其原相机。训练清单记录所用方法，采用相机校正时另在 `training_alignment.json` 保存核验残差与各训练相机的修正。

本批面向原记录相机的最终对照对全部低分车型使用 `foreground`。三种原本达线的车型复用原权重。首轮 `aligned` 的训练相机回放和正式视角复测分别保存。在同一车型中比较容量、低透明度区域补点、固定几何后精调球谐颜色，以及增加相邻训练照片间实测深度的结果见调查。[前景低分调查](../../../../outputs/vehiclegs/psnr19/调查与优化.md) · [固定相机复验与权重](../../../../outputs/vehiclegs/psnr19/固定相机复验.md)

```bash
work=/workspace/RoadSceneGS/outputs/vehiclegs
key=200-400/2024_04_21_14_27_15
python -m vehiclegs.reconstruction.train "$work/$key/prepared" \
  --output "$work/psnr19/$key/fixed_camera/direct" --budget 46000 --recipe foreground --gpu 0
```

### 从训练照片核对深度和相机方向

同一采集的 JPEG、深度及 ARKit 相机标定可能采用不同光栅方向。确定留出与邻帧后，准备入口在训练序列中均匀抽取至多 8 对相邻照片，比较原方向和绕光轴旋转 180° 两个假设。程序在两种方向都有有效实测深度的同一组像素上，使用双向匹配的实拍特征计算跨帧重投影误差。当至少 3 对且不少于有效对数的 75% 都满足“旋转后的中位误差加 1 像素，小于原中位误差的四分之一”时，对整条采集同步校正深度、置信度、相机主点与相机坐标轴。其余情况使用原方向。准备清单的 `raster_alignment` 保存决定和逐对误差，训练与验收均使用这次决定。

### 约束完整视幅中的车外透明度

训练默认使用 `baseline`。可用 `--recipe balanced_silhouette` 对同一输入、相机、预算和随机种子拟合轮廓候选。它沿用完整前景的黑底颜色、原有轮廓与可信深度监督，同时惩罚轮廓外高斯的不透明度。新增的车外项跳过紧贴轮廓的 2 像素，使轻微标注误差保有余量。对距轮廓大于 2 且不超过 12 像素的区域，惩罚值除以该环带的面积并乘 0.20。更远处除以车辆前景面积，避免大幅空背景稀释少量杂影。两处均同时计入不透明度及其平方。车内距轮廓不超过 5 像素的区域按自身面积计算透明度不足的平方误差，权重为 0.28，用于保护车轮、镜杆等薄结构。每 8 次更新另以原内参渲染一次完整视幅，约束常规训练裁窗之外的远处不透明度。[开发实拍、配方与冻结决定](../../../../outputs/vehiclegs/generalization/selection.json)

现行代表清单中每行给出只读准备目录和候选权重的相对路径。以下命令复用或拟合垃圾车的冻结候选。将车身组换为 `truck` 可处理普通栏板货车。四辆独立新车中的三辆出现新增可见退化，实际采用的权重按整车三个实拍视角复核后记录。[逐车采用结果](../../../../outputs/vehiclegs/generalization/车型与实拍验收.md)

```bash
work=/workspace/RoadSceneGS/outputs/vehiclegs/generalization
python -m vehiclegs.reconstruction.train --manifest "$work/representatives.json" --groups garbage_truck --recipe balanced_silhouette --gpu 0
```

## 独立骑手与行人资产

公路自行车骑手、摩托车骑手、站姿行人各占一个案例目录。`source/` 保存本次素材及来源许可，`prepared/` 保存统一到米制物体坐标的训练与留出相机、前景和光轴深度。`direct/gs.pth` 是可以回读的高斯权重，配套的 `asset.json` 记录类别、朝向、宽长高和点数。`evaluation/` 包含逐视角指标、与参考图并列的对照图、四方位预览和环绕视频。

- **自行车与骑手。** Andy Woodhead 的带纹理公路车骑手网格采用 CC BY 4.0 许可。去除独立的展示底座后，以轮胎外径 0.68 米作为尺度假设。在两个仰角各渲染 24 张训练图，另外留出八个新方位。轮内空隙、辐条和人车接触部位均计入外观与轮廓检查。留出的 RGB 与深度来自同一网格的新相机，因此衡量的是高斯模型对该素材的还原。[作者与模型](https://sketchfab.com/3d-models/cyclist-racing-position-free-3d-printable-f97acacd76be484dbf0243d82f6a1c44)
- **摩托车与骑手。** novusod 的《Low Poly Male Biker》采用 CC BY 4.0 许可。使用原 glTF 网格的米制尺度，将前后轮胎最低点找平，再将带骑手的整车转换到物体坐标。记录的宽长高取自变换后的网格包围盒。使用 48 个网格渲染视角训练 30,000 点权重，另留八个方位检查轮廓、外观和深度。[作者与模型](https://sketchfab.com/3d-models/low-poly-male-biker-f1a7290f39a44a7caa51ec87ac92cf86)
- **站姿行人。** HuMMan-Recon 同步帧 `p000455_a000986/000000` 的深度相机与彩色相机有各自的内外参。逐路将有效深度回投并配准到彩色图，通过人体前景提取米制表面。机位 001、004、008 固定留作实拍验收，其余七路提供训练和几何初始化。使用范围遵循 S-Lab 非商业许可。[数据与许可](https://huggingface.co/datasets/caizhongang/HuMMan)

行人的 `human_surface` 训练先将七台训练相机的彩色图、人工前景和有效深度融合到 4 毫米体素网格，再用训练相机间的纹理重投影和实测深度细化人体表面。肢体边缘的深度回波较少，程序将实拍前景边缘回投到邻近表面，剔除与其他训练机位轮廓不一致的点，用保留下来的点补充初始化。程序从人体表面生成 30 个环绕视角，在可见的来源相机间比较局部纹理，约束稀疏机位之间的颜色和几何。真实训练图及其轮廓与这些派生视角共同监督高斯模型。实拍边缘保留颜色和覆盖率监督。派生图的轮廓由估计表面投影得到，训练时仅在其内侧超过 3 像素或外侧超过 5 像素的区域施加对应约束。颜色拟合到一阶球谐，更高阶系数保留为零以适配现有九字段权重。来源相机、派生视角和初始化点数分别记录在 `direct/training.json`。三份资产的准备数据均以图像左上角为原点，像素中心坐标为列号、行号各加 0.5，相机深度沿正向光轴计量。

在项目容器和 Pixi 环境中从本子仓运行。`source/` 已随案例保存。需要复现时，下面的命令在新目录使用同一份来源重新生成训练输入和权重。`gpu` 填写当前空闲卡号。

```bash
work=/workspace/RoadSceneGS/outputs/vehiclegs/road_users
gpu=0
rebuild=$(mktemp -d "$work/rebuild.XXXXXX")
mkdir -p "$rebuild/cyclist" "$rebuild/motorcycle" "$rebuild/pedestrian"
cp -R "$work/cyclist/source" "$rebuild/cyclist/source"
cp -R "$work/motorcycle/source" "$rebuild/motorcycle/source"
python -m vehiclegs.reconstruction.cyclist "$rebuild/cyclist"
python -m vehiclegs.reconstruction.motorcycle "$rebuild/motorcycle"
python -m vehiclegs.reconstruction.humman "$work/pedestrian/source" "$rebuild/pedestrian/prepared"
python -m vehiclegs.reconstruction.train "$rebuild/cyclist/prepared" --output "$rebuild/cyclist/direct" --budget 30000 --recipe appearance --gpu "$gpu"
python -m vehiclegs.reconstruction.train "$rebuild/motorcycle/prepared" --output "$rebuild/motorcycle/direct" --budget 30000 --recipe appearance --gpu "$gpu"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 python -m vehiclegs.reconstruction.train "$rebuild/pedestrian/prepared" --output "$rebuild/pedestrian/direct" --budget 48000 --recipe human_surface --gpu "$gpu"
```

以下命令重新加载交付权重，渲染留出相机，统计完整前景外观、轮廓和有效深度误差，并生成环绕视频。验收要求每个留出视角同时达到轮廓交并比 0.90、完整前景 PSNR 23 dB 和有效重叠像素深度绝对误差中位数不超过 0.10 米。前景 PSNR 将未覆盖的标注前景计为黑色。深度还单列有效测点覆盖率。复验新训练的权重时，将下面的 `work` 指向 `rebuild`。

```bash
work=/workspace/RoadSceneGS/outputs/vehiclegs/road_users
python -m vehiclegs.evaluation.road_users "$work/cyclist" --gpu 0
python -m vehiclegs.evaluation.road_users "$work/motorcycle" --gpu 0
python -m vehiclegs.evaluation.road_users "$work/pedestrian" --gpu 0
```
