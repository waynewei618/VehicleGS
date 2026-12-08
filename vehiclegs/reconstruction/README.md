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

下面以首批清单中的东风垃圾车为例，历史清单为这辆车保留了原组名 `truck`。准备阶段读取本地 Segment Anything ViT-B 权重 `local_assets/semantics/SAM-ViT-B/sam_vit_b_01ec64.pth`。道路车辆还使用同级目录 `Mask2Former-Swin-L-Mapillary/` 的语义模型，约束停车场相邻车辆、墙柱和地面引起的轮廓漂移。准备命令返回本次生成或复用的训练输入路径。修正标注后，将这条路径交给单车训练；批量代表清单按其中冻结的输入和预算取数。单车命令可用相同配方重新拟合已采用模型，同参数待复核候选可直接继续验收。省略 `--groups` 可依次训练清单中的各组，已完成且与准备资料一致的模型会复用。

```bash
work=/workspace/RoadSceneGS/outputs/vehiclegs
case_dir="$work/2024_07_01_14_11_39_垃圾车_东风"
set -e -o pipefail
# case_file 指向本次核对的案例，包括按帧绑定的标注 PNG。
case_file="$case_dir/来源标注/case.json"
prepared=$(python -m vehiclegs.reconstruction.data "$case_file" --output-root "$work" --gpu 0 | tee /dev/stderr | tail -n 1)
run=$(python -m vehiclegs.reconstruction.train "$prepared" --recipe baseline --budget 100000 --gpu 0)
python -m vehiclegs.evaluation "$run" --gpu 0
```

### 逐车训练和采用

默认工作根是 RoadSceneGS 项目下的 `outputs/vehiclegs/`。首次准备按完整采集键定位原 ZIP，使用采集目录名、复核后的中文车型及可确认的品牌型号创建车目录。另一分卷的同名采集发生目标冲突时，车目录名补充分卷。批量选车仍按 `representatives.json` 的完整采集键和车身组进行。工作根的[车辆索引](../../../../outputs/vehiclegs/车辆索引.md)列出各车当前状态。

现有车辆的原始实拍和测深保存在外部数据集的分卷 ZIP，车目录中 `车辆.json` 记录完整采集键，`训练输入/capture.json` 的 `archive` 记录分卷路径。使用案例标注的车辆从 `来源标注/case.json` 读取实际案例。既有训练清单中的绝对 `case_path` 是拟合时记录的来源路径。迁移时沿用的实拍对照在 `实拍验收/comparison.json` 中以车目录为基准记录各对照权重，原采用理由可读 `实拍验收/visual_review.json`。

准备命令返回本次训练输入的位置。第一次写入车内的 `训练输入/`，换标注或留出划分时将独立输入放入本车的待复核轮次。单车和批量训练返回本车的 `待复核/<轮次>/`，候选权重为其下的 `模型/gs.pth`，拟合记录和日志随轮次保存。实拍对照完成后由复核人显式采用，当前权重和对照分别从车目录的 `模型/` 与 `实拍验收/` 打开。更换采用版后，可在 `历史实验/` 回查上一版。[复核与采用命令](../evaluation/README.md#单车检查)

### 复现 H6 首例

H6 的既有案例展示语义候选、本车掩码、初始点云和高斯训练。新增候选的逐帧对照、初始化点云 PLY 与高斯 PLY 从车辆索引进入该车的待复核轮次。[车辆索引](../../../../outputs/vehiclegs/车辆索引.md) · [H6 历史案例](3DRealCar单车训练流程.md)

## 从实拍到权重

1. **对齐观测并提取本车。** 从原始分卷配对照片、相机和实测深度，按置信度筛除无效回波。用训练锚帧的目标轮廓和相机定位本车，多张锚帧可共同约束其可见范围。道路车辆同时使用单帧语义作为类别证据。将前景点、背景点和搜索框送入 SAM，在当前实拍上分开本车、邻车和背景。相邻训练帧之间用往返光流和亮度一致性核对部件，按各帧实际可见性修正轮廓。连续失配时可在案例的 `train_anchors` 和 `masks` 中加入按原图核对的训练轮廓。用于同划分重训的案例可用 `training_frames` 固定已配对的训练帧号。程序核对其与留出和隔离邻帧的排除关系。
2. **分别确定图像轮廓和米制表面。** 训练图像保存初步实例轮廓 `instance_mask`、邻帧核对后的几何修整输入 `pre_geometry_mask` 和最终二维前景 `mask`。多视角实测深度与训练轮廓共同确定车辆尺寸和坐标。对道路车辆再将当帧的原始测点转换到这个车体坐标，用落在车体内的测点给 SAM 提供前景提示，用通向车外的远处回波给出背景提示。被实测车身围住的玻璃区域不产生背景提示。复核后的主体轮廓与已核准的附件限制同类邻车混入，训练侧补标帧沿用本身的轮廓。镜壳、轮辋和玻璃可以保留颜色监督，深度需另行核对。将原始测点投回其他训练相机，对照相同光轴深度、可见前景和融合表面，排除透过玻璃等不可靠的回波。用最终通过的原始测点重新融合 `points.npz`。近拍时先将包围盒边与相机近裁面求交，再投影可见部分。相连的实测表面确定水平中心和宽长，实测点和多方向轮廓共同约束车顶。车底取自实测低点，若周边深度支持地面拟合，再限制车底最大下探范围。相机和点云同步变换，并核对相机坐标和像素投影。正面锚帧确定车头，叉车使用前叉与车尾的相对拍摄方向确定纵轴。车体坐标为 X 横向、正 Y 向前、正 Z 向上，尺寸单位为米。
3. **固定点数优化。** 从有多视角支撑的彩色点初始化高斯，在训练相机下渲染颜色、透明度和期望相机轴深度，优化位置、尺度、旋转、不透明度和三阶球谐颜色。优化同时考虑前景颜色和局部结构，将贡献较低的高斯重新分配到训练图像梯度较大的区域，总点数受预算约束。训练只读取训练视角。权重和实拍质量验收分开保存。

对来源标为叉车、装载机、接驳车或货车的采集（本批货车包括栏板货车和东风垃圾车），有至少四张已核对的训练轮廓时，准备阶段还在车体坐标下估计多视角共同支持的空间。一个体素只有投进某张照片的画面才计入该视角的投票。将这些体素投回当前照片，结合实测深度给 SAM 提供车体与背景提示，可恢复驾驶室、铲斗等在单帧初步分割中缺失的部分。若已在训练图上量取双叉，案例可用 `fork_faces.training_frame` 记录见证帧，用 `quads_world_m` 保存源世界系中两片叉面各四个按边界顺序排列的顶点，首、末点在叉根。准备阶段将叉面投回见证帧核对，再按每帧的相机和实测遮挡确定可见轮廓。缺测处可以监督图像和轮廓，深度监督仍来自通过几何检查的原始测点。若细小外后视镜反复被车身轮廓裁掉，可用多张训练实拍量取镜壳与支架的空间范围。案例的 `mirror_regions.training_frames` 记录量取所用训练帧，`regions_world_m` 逐个保存来源世界坐标系下、以米计的包围区域顶点。每个区域需在至少两个已核对的训练轮廓上有可见支撑。已有整车轮廓仅补正局部部件时，将相应训练帧列入 `mirror_regions.part_only_frames`。这些照片用于图像对应，整车空间投票继续使用至少四张独立核对的完整轮廓，避免某个方向的密集补标淹没侧面或尾部证据。在其他训练帧，仅恢复区域内有相邻标注对应、且当帧没有更近实测遮挡的像素。近邻对应中的小孔还需当前实拍的初步轮廓支持。[多视角轮廓、货叉与后视镜投影](equipment.py)

客车案例提供已量取的镜体范围时，也使用上述整车轮廓复核。若还有同一部件在至少三个训练机位的像素轮廓，可在 `mirror_regions.part_masks` 中按部件名称、训练帧号给出二值图的相对路径。镜壳和支架分别量取。准备阶段在米制车体坐标中交会这些轮廓，只从照片看到的表面取色，剔除有更近实测遮挡的样本，再将其加入高斯初始点。在其他训练照片中，投影位置还需与该处实拍颜色相符。已核对的训练锚帧仅在标出的部件像素内补回轮廓。这些点数、见证帧和各帧增补像素写入 `preparation.mirror_surface`。原始有效深度与留出照片沿用冻结输入。[部件表面取样](equipment.py) · [训练输入与点数记录](data.py)

`训练输入/capture.json` 记录训练与留出帧、排除邻帧、尺寸和坐标变换。`模型/gs.pth` 是九字段权重，`模型/asset.json` 是候选元数据，`模型/training.json` 保存训练帧、步数、点数、耗时、PyTorch 峰值显存分配量和损失。另存四个方位的训练视角对照图，便于在冻结权重前检查掩码、车头和细节。元数据分别保存输入 RGB-D 估计的尺寸，以及训练后渲染深度回投所得的可见主体尺寸。已有完整训练输入时，可在同车目录独立拟合并验收下一轮候选。[复用准备资料重训](3DRealCar单车训练流程.md#复用准备资料重训)

同车 HUGSIM 对照及 RoadSceneGS 放置检查见[实拍验收](../evaluation/README.md)。

### 低分车辆的定向重训

原模型任一留出视角的完整前景 PSNR 低于 19 dB 时，可为该车单独拟合候选。开发案例的 `reserved_holdout` 保存原正式帧号，`holdout` 保存独立标注的开发帧号。准备阶段先从可用配对序列中排除两组帧及其各自前后两帧，再传播训练轮廓、融合训练点云。训练配方在开发实拍上比较，选定后以原正式划分重训。每个新配方自动写入本车的候选轮次目录。[冻结的逐车选择及开发指标](../../../../outputs/vehiclegs/generalization/低分复验/selection.json)

`--recipe foreground` 在原有颜色、局部结构、轮廓和深度损失上，增加完整轮廓内的黑底 RGB 均方误差，并对亮前景漏渲染提供透明度梯度。`--recipe aligned` 在此基础上，用有可信深度的训练角点建立跨相机双向光流对应，估计受米制位置与旋转先验约束的训练相机修正。留出一部分训练特征检验重投影残差，渲染验收照片时使用其原相机。训练清单记录所用方法，采用相机校正时另在 `training_alignment.json` 保存核验残差与各训练相机的修正。

本批面向原记录相机的最终对照对全部低分车型使用 `foreground`。三种原本达线的车型复用原权重。首轮 `aligned` 的训练相机回放和正式视角复测分别保存。在同一车型中比较容量、低透明度区域补点、固定几何后精调球谐颜色，以及增加相邻训练照片间实测深度的结果见调查。[前景低分调查](../../../../outputs/vehiclegs/generalization/低分复验/调查与优化.md) · [固定相机复验与权重](../../../../outputs/vehiclegs/generalization/低分复验/固定相机复验.md)

```bash
work=/workspace/RoadSceneGS/outputs/vehiclegs
car="$work/2024_04_21_14_27_15_旅行车_大众C-Trek"
python -m vehiclegs.reconstruction.train "$car/训练输入" \
  --budget 46000 --recipe foreground --gpu 0
```

### 从训练照片核对深度和相机方向

全量离线建库先核对每张 JPEG 与实测深度图的宽高比。按照片宽度缩放至深度图宽度时，高度相差超过一个深度像素的帧缺少当前投影所需的配准依据。程序将其帧号及两组尺寸写入资产报告的 `preparation.automatic_selection.unregistered_rgb_depth_rasters`，用其余配准帧选择训练与留出视角。留出前后两帧的隔离范围按原始配对顺序计算。相邻帧各自配准但图像尺寸不同的情况下，两帧之间的光流与附件匹配无投票权，各帧沿用各自的实拍与米制几何。

自动建库将缺少前景或深度见证的训练帧号记入 `preparation.rejected_train_ids`。人工案例显式冻结训练帧号时，缺少其中任何一帧都会终止该车的准备，以维持人工选定的实拍划分。

同一采集的 JPEG、深度及 ARKit 相机标定可能采用不同光栅方向。确定留出与邻帧后，准备入口在训练序列中均匀抽取至多 8 对相邻照片，比较原方向和绕光轴旋转 180° 两个假设。程序在两种方向都有有效实测深度的同一组像素上，使用双向匹配的实拍特征计算跨帧重投影误差。当至少 3 对且不少于有效对数的 75% 都满足“旋转后的中位误差加 1 像素，小于原中位误差的四分之一”时，对整条采集同步校正深度、置信度、相机主点与相机坐标轴。其余情况使用原方向。准备清单的 `raster_alignment` 保存决定和逐对误差，训练与验收均使用这次决定。

### 自动采集的相机校正与训练帧排除

冻结留出视角及其相邻配对图后，COLMAP 用训练照片间的匹配点、固定的相机内参和环绕重叠视角估计相机轨迹。程序用训练视角中同时有三角化点和实测深度的像素恢复尺度，将轨迹对齐到来源世界坐标并按拍摄时间插值相机修正。掩码投影、米制点云融合和拟合使用这些校正后的机位。配准至少应覆盖 90% 的训练照片，至少半数训练照片有尺度见证，逐视角尺度的相对中位绝对偏差上限为 6%。证据不足时记录原因，按来源位姿生成可回读候选。单车报告的 `preparation.automatic_selection.camera_registration` 保存配准覆盖、尺度与机位变化，以及在训练侧模拟隔离邻帧后的插值误差。[相机估计与米制尺度](registration.py)

选择车头和轮廓传播的起始帧前，还会复查已配准采集中的小面积初始轮廓。其他训练锚帧的车面测点投回该照片后，如果至少三个视角能在图中见证车辆，而这些投影大多落在小轮廓外，程序排除这张训练照片，重新从其余锚帧判断方向。这可拦住把地上草丛或单个车轮当成整车起点的情况。排除记录包括图中位置及其他视角的投影覆盖率。[起始实例核对](automatic.py)

并排停车有时会使两辆车的测点连在一起，把第一次融合的车体撑宽。对有相机配准的乘用车，当初估宽度超过 3 米且超过初估长度的 65% 时，程序取至少四张训练锚帧各自最大的连通轮廓，核对哪些实测点能被其他机位共同见证。机位覆盖车头、车尾和两侧，且这批测点给出长度相近、宽度至少缩小四分之一的车身时，按这批测点重算车辆坐标和范围。横向另留 18 厘米，供后视镜等外伸部件使用。轮廓复核和最终点云融合都使用该范围。初估尺寸、复核尺寸和参与的锚帧记在 `preparation.automatic_selection.body_extent_refinements`。[训练车体范围复核](data.py)

对自动公路车辆，程序先用训练锚帧、相邻图像、实测深度及 SAM 修正实例轮廓，再将多视角共同支持的车体投到每张训练照片。外侧保留后视镜和支架的余量。超出余量的大连通块若有车体外的测距见证，或远超车体投影，则记录疑似粘连区域。车体内部出现一整片实际命中车面的测距像素且被轮廓漏掉时，记录疑似漏分区域。无法可靠修正的帧退出轮廓传播、点云初始化和高斯训练。程序从保留帧重新准备数据，要求至少 12 张训练照片和 3 张可用训练锚帧。若原锚帧不足，从已通过当前轮廓检查的训练照片中按观测方向分散选取替补，并以自动轮廓作为下一轮起点。用于判断车头的锚帧被剔除时，将纵向符号标为待核。[逐帧冲突判定](foreground.py) · [排除及重新准备](data.py)

车窗可能缺少测距回波，或量到玻璃后的背景。几何修整裁去了初始实例与相邻图像支持的像素时，程序回查训练轮廓共同确定的三维车体表面。在表面投影覆盖该像素且当帧没有更近的测量遮挡时，恢复它的轮廓和颜色监督。深度监督继续使用通过测距一致性检查的像素。报告的 `preparation.automatic_selection.restored_training_outline_px` 按帧记录恢复面积，单位为训练图像像素。

对于已配准乘用车的自动训练轮廓，再只从落入车体的测距像素选择分散的提示点，让 SAM 在原照片上独立分割同一辆车。程序在可见侧窗旁投影后视镜可能出现的范围，在原轮廓向外伸出的部分寻找实际图像提示，重新查询车身与镜壳。投影范围只用于选点。可信的新轮廓须覆盖至少 90% 的车面测距像素，并与原轮廓有足够重合。整车查询只找回一部分疑似镜壳时，在该处原图上单独查询部件，仅保留与已有图像轮廓重合的可信像素。局部镜壳仍无法确认，或有争议的边缘连片得到车体外实测的支持时，该帧退出训练。修整后再次检查主体漏分和轮廓外溢。逐帧增减像素数写入 `preparation.automatic_selection.independent_instance_updates`。[实例复核与后视镜提示](foreground.py)

每张排除照片的帧号、原因、图像区域和对应测量写入 `preparation.automatic_selection.excluded_training_masks`。实拍图像仍保存在来源包。相机求解发生在轮廓检查前，因此这张照片中的静态场景特征仍可能参与相机轨迹估计。独立留出及其隔离邻帧全程与训练数据分开。[实拍验收](../evaluation/README.md)

最后用测得的乘用车尺寸回查点云。与主体不连通、且超出车体实测范围 45 厘米以上的零散点会从高斯初始化中移除，计数写入 `preparation.automatic_selection.distant_initialization_points_removed`。与主体连续的测点可以保留外伸附件。这样可以避免邻车残留的少数测点在优化中被分裂成整片杂影。[最终点云核对](geometry.py)

### 约束完整视幅中的车外透明度

批量入口对新采集使用 `balanced_silhouette`。独立单车训练入口默认使用 `baseline`，也可显式选择 `--recipe balanced_silhouette`。该配方沿用完整前景的黑底颜色、原有轮廓与可信深度监督，同时惩罚轮廓外高斯的不透明度。新增的车外项跳过紧贴轮廓的 2 像素，使轻微标注误差保有余量。对距轮廓大于 2 且不超过 12 像素的区域，惩罚值除以该环带的面积并乘 0.20。更远处除以车辆前景面积，避免大幅空背景稀释少量杂影。两处均同时计入不透明度及其平方。车内距轮廓不超过 5 像素的区域按自身面积计算透明度不足的平方误差，权重为 0.28，用于保护车轮、镜杆等薄结构。每 8 次更新另以原内参渲染一次完整视幅，约束常规训练裁窗之外的远处不透明度。[开发实拍、配方与冻结决定](../../../../outputs/vehiclegs/generalization/selection.json)

现行代表清单中每行给出只读准备目录和候选权重的相对路径。以下命令复用或拟合垃圾车的冻结候选。将车身组换为 `truck` 可处理普通栏板货车。四辆独立新车中的三辆出现新增可见退化，实际采用的权重按整车三个实拍视角复核后记录。[逐车采用结果](../../../../outputs/vehiclegs/generalization/车型与实拍验收.md)

```bash
work=/workspace/RoadSceneGS/outputs/vehiclegs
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
