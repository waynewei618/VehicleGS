# VehicleGS 建库问答

## 2026-12-03 · 如何从 3DRealCar 补全车辆资产并复用已有预训练车辆

用户将目标从按车型挑少量代表调整为遍历全部采集、只去除相似车辆，并把覆盖车辆尺寸放在首位。后续又明确从已有的 110 辆预训练车辆开始，以可独立加载的压缩发布库为唯一种子来源。原始 HUGSIM 数据计划清理，因此已有车的尺寸从发布清单读取，轮廓和颜色从压缩权重渲染，已知采集直接引用已发布资产。

车身形态决定可比较的范围。运动风格与驱动方式可以同时出现在多种车身上。原标注为 Sports Car 的 Model 3 进入轿车组，BRZ 进入固定顶双门轿跑组，特殊车型里的校车和叉车也分别归组。构建前先完成归类，每辆候选只同已发布代表比较，以避免失败任务或间接相似关系遮蔽尺寸缺口。

本地数据清点确认 12 个车辆 ZIP 共 2,584 个采集目录，其中 110 个已有来源 ID 均能唯一精确命中。一次隔离核查仅挂载了压缩库和运行环境，成功从权重生成了全部 110 份代表特征。另用 31 个新候选做针对性核查，采集 `200-400/2024_04_13_10_42_08` 与已有资产 `2024_06_04_15_45_41` 在四个方位通过轮廓、结构和颜色比较。其余 30 个保留待建。这是该批候选的选择结果，全库新增数量须在逐车构建后统计。接口、门槛和运行步骤由项目说明维护。[VehicleGS 使用说明](README.md)

### 同日补充：从实拍源数据建库是否需要先训练教师模型

旧库以每辆车已有的大高斯模型提供压缩监督。新库规划采用实拍前景、RGB 和有效深度直接训练紧凑模型。是否值得增加逐车教师，留待同采集、同点数预算的实拍留出质量与总 GPU 时对照决定。本次落实目录架构。用户确认复用以成像外观可直接替换为准，允许轻微曝光或白平衡变化，明显异色、硬阴影和持续反射差异需分别保留。[目录职责及数据位置](README.md)

### 首辆同车对照：哈弗 H6 的直接训练与 HUGSIM 权重

2026-12-03 选择已有 HUGSIM 预训练权重的白色哈弗 H6（`0-200/2024_07_05_16_13_43`）作为首车，以 RoadSceneGS 项目根目录的 `outputs/` 存放调试产物。源数据有 227 张可配对实拍，其中 212 张用于训练，3 张有人工部件标注的照片留作验收，另有 12 张相邻实拍排除。在训练侧修正远车粘连并检查四个方位的训练渲染后，冻结 43,000 点的直接训练模型，与 HUGSIM 原始模型（444,513 点）及其压缩模型（43,000 点）共用实拍相机比较。后两者共享一个仅由训练侧估计的米制刚体配准。HUGSIM 的原始实拍训练帧划分未知。

直接训练模型通过 RoadSceneGS 权重回读与非单位尺度放置检查。三个实拍留出视角的轮廓 IoU 为 0.956–0.964，可信重叠前景的深度绝对误差中位数为 3.52–4.20 厘米，两项均达首轮门槛。前景 PSNR 分别为 21.87、22.43、18.87 dB，三帧均低于预定 23 dB，调试权重未发布。三帧上的轮廓、深度与前景 PSNR 均优于本次配准下已有的两份 HUGSIM 权重；保险杠边缘、轮辐和尾门细节仍有模糊。此单车结果支持继续评估直接训练路线，教师模型的普遍收益仍需更多采集和可比的训练划分。[实拍对照图](../../outputs/vehiclegs/0-200/2024_07_05_16_13_43/evaluation/comparison.jpg) · [完整指标](../../outputs/vehiclegs/0-200/2024_07_05_16_13_43/evaluation/metrics.json) · [重建与运行](vehiclegs/reconstruction/README.md)

### 每个车身组各训练一辆时，如何选代表并比较结果

本次以去重库存中已识别的 16 个实际车身组为范围。分类词表另有摩托车、拖拉机、扫路车和挖掘机，本次库存中的采集数均为零。SUV 复用上面的 H6，其他组各选一个完整采集。优先选有同采集 HUGSIM 资产且实拍能确认车身形态的车辆。原表记作红旗 H5 的车辆，实拍与已有资产渲染均呈 SUV 外形，轿车对照改用比亚迪秦。原选的别克采集实拍有独立行李厢，旅行车改用大众蔚领。两条照片复核结果已存回分类规则，供后续判重使用。神骐 F30 细分为皮卡，其独立货斗对应本次 ME 放置的轻型货车粗类。

每辆车冻结三个实拍留出视角，同时隔离其相邻照片。缺少官方前景的车辆在原照片上分别生成和复核训练轮廓及留出轮廓。评价使用各自的实拍相机和可信深度。7 辆可与本采集 HUGSIM 原始及压缩权重比较，其他 9 辆保留实拍与直接训练结果。三轮车、叉车、小型作业车、压路机和装载机均保留其实际车身组，下游暂缺这些类别的放置语义。[代表采集与参考绑定](../../outputs/vehiclegs/representatives.json) · [实拍验收方法](vehiclegs/evaluation/README.md)

在有同采集对照的 21 张照片上，完整标注前景的 PSNR 中位数为直接训练 18.87 dB、HUGSIM 原始权重 14.90 dB、HUGSIM 压缩权重 15.00 dB。直接训练在其中 20 张上最高。这批采集可以直接从 RGB-D 拟合紧凑权重，省去了新建逐车大模型的训练。HUGSIM 原训练帧划分未知，且本次未在相同数据划分与训练预算下单独改变教师监督，因此这些数字只衡量三份权重对同组照片的重现效果。[逐车型验收及同帧对照](../../outputs/vehiclegs/车型验收汇总.md)

16 份权重均完成回读。48 张留出中，轮廓、前景颜色、可信深度分别有 34、2、42 张通过对应门槛。同时通过三项的两张来自旅行车和敞篷车，各有一张。按每辆车三张都通过的要求，本批新增合格资产为零。11 辆有下游类别映射的车辆通过三方位实际放置。权重与验收材料保存在项目调试目录，正式发布库仍为 `/data/vehicle_assets/`。[完整统计与单车结果路径](../../outputs/vehiclegs/overview.json)

### 哪些原因使留出前景 PSNR 低于 19 dB，哪些优化能迁移到原相机

2026-12-03 对上述批次按固定原相机重新渲染，16 辆车的 48 帧中有 30 帧低于 19 dB，涉及 13 辆。按每帧前景 RGB 平方误差最大的区域分类，24 帧集中在已经渲染到的车身内部，6 帧集中在漏渲染像素。内部误差占主导的照片中，统一 RGB 偏差能解释的误差比例中位数为 0.3%，各轴不超过 3 像素的平移能解释 20.3%。这些量只定位问题，无法单独区分纹理、局部几何、反光和相机位姿。叉车的三张官方轮廓均包含部分驾驶室通孔中的真实背景，仅在实拍上圈出的通孔区域便占原前景平方误差的 13%–26%。三轮车透明雨帘中也能看到随视角变化的环境。[实拍定位与逐帧误差](../../outputs/vehiclegs/psnr19/调查与优化.md)

先在四辆代表车另留的 12 张照片上比较配方，再冻结 13 辆候选并用原点数重训。旅行车开发集的三张照片在校正训练相机后都超过 19 dB，但这一收益没有稳定迁移到原相机。首轮 48 张中的 19 dB 达线数从 18 降为 15，包含五张原达线帧回退。用同一权重回放各车 16 张训练照片，H6 在拟合相机下比记录相机的逐帧增益中位数为 6.80 dB。改善训练重投影残差本身不足以证明原相机下的重建有所改善。叉车补充四张训练轮廓锚后，三个原视角均提高，三轮车的点数从 18,000 翻倍到 36,000 在开发集最低分上只增加 0.01 dB。[首轮开发与冻结决定](../../outputs/vehiclegs/psnr19/selection.json) · [训练相机回放](../../outputs/vehiclegs/psnr19/training_pose_replay.json)

据此另行冻结统一对照，全部 13 辆保留记录相机、加强完整前景监督，沿用原预算，额外拟合八份需要改变配方的权重。两厢车与厢式车另选六张实拍，重新隔离帧和邻帧并从头做配对训练，六张均提高，逐帧增益中位数为 0.21 dB。回看原 48 张，30 张原低分均有数值提高，中位增益为 0.33 dB，原已达线的 18 张全部保住。哈弗 H6 的 00666 从 18.87 提高到 19.33 dB，压路机的 00610 从 18.98 提高到 19.27 dB。三个视角均达 19 dB 的车型由 3 个增加到 4 个，另有 12 辆的 28 张仍低于 19 dB。48 张中仍只有两张同时满足正式颜色、轮廓和深度门槛，整车通过数为零。此次单种子实验支持对这批候选保留原相机，微小数值变化的可重复性、其他车的泛化以及遮挡表面的真实质量仍需独立证据。每个车型在复验清单中各对应一份候选或复用权重。[固定相机复验与逐车权重](../../outputs/vehiclegs/psnr19/固定相机复验.md) · [全部原始指标](../../outputs/vehiclegs/psnr19/fixed_camera_results.json)

### 同日复核 · 小型接驳车和客车的轮廓退化，以及垃圾车的车型归属

用户指出上一轮小型接驳车、客车的部分画面比原权重差，也指出此前表中的东风货车为垃圾车。复测时保持留出相机、分辨率和点数预算一致。对距实拍轮廓超过 5 像素的区域累加渲染透明度，得到以全不透明像素为单位的等效面积。上一轮完整前景配方使客车 00745 的这项面积从约 1,841 增至 7,262，小型接驳车 00789 从约 340 增至 7,599。两图的车内漏渲染都有减少。两项可以同时发生，单看完整前景 PSNR 会漏掉车外杂影。[同帧回放记录](../../outputs/vehiclegs/generalization/_work/legacy/control.json)

东风 `0-200/2024_07_01_14_11_39` 的源表第 570 行把大类标为 Big Truck、型号标为“垃圾车”。侧后方能看到专用厢体与垃圾装卸装置。另两条 HQ200 记录也有相应型号与实拍证据。三条采集归入 `garbage_truck`，东风原 HUGSIM 权重和 ME 放置粗类沿用既有绑定。新增的普通货车 `400-600/2024_04_23_09_46_10` 有独立驾驶室和敞开栏板货台。此前 16 组代表的实验按原清单解释，后续代表清单将两类分开。[车型实拍](../../outputs/vehiclegs/generalization/classification/vehicles.jpg) · [来源表行](../../outputs/vehiclegs/generalization/classification/sources.json) · [17 类代表](../../outputs/vehiclegs/generalization/representatives.json)

独立轿车宝来初次融合仅留下 76 个训练视角、4,403 个点，车身包络宽长高约 0.84 × 1.48 × 0.53 米。核查 24 对训练照片发现，原相机和深度投影到下一帧时与实拍特征相差 102.1 像素（中位数）。对齐深度、置信度、主点和相机坐标的 180° 光栅方向后，同一批特征的误差降至 1.92 像素。修正发生在读取该车最终留出分数之前。使用原冻结帧号重新准备后，128 个训练视角都得到有效前景，融合保留 436,676 个点，估计宽长高为 1.78 × 4.43 × 1.54 米。这些是 RGB-D 估计尺寸。宝来用于检验冻结损失的跨车效果，输入准备环节曾用该车的训练照片诊断。[训练照片核查](../../outputs/vehiclegs/generalization/new/0-200/2024_06_04_15_42_35/annotations/raster_pose_diagnostic.json) · [原输入诊断](../../outputs/vehiclegs/generalization/new/0-200/2024_06_04_15_42_35/raw_orientation/diagnosis.json) · [修正后准备清单](../../outputs/vehiclegs/generalization/new/0-200/2024_06_04_15_42_35/prepared/capture.json)

本轮在 4 辆开发车上比较后，冻结了兼顾车外透明度与车内薄边的候选。16 辆历史代表在原 48 张照片上回归，另取 4 辆新车的 12 张独立留出检验迁移。新车的远处轮廓外透明度占前景面积的中位数从 9.20% 降至 7.39%，但前景 PSNR 中位数从 17.95 降至 17.08 dB。独立轿车的轮胎边缘出现细弧，客车后视镜出现拖影，叉车护顶与门架缺面，因此默认继续使用原配方。逐车审阅后，17 个代表中仅哈弗 H6、敞篷车和新增栏板货车采用新候选，小型接驳车和原客车均采用原权重。原来低于 19 dB 的 30 张照片中，按最终采用的权重只有 3 张提高，1 张跨过 19 dB，原已达线的 18 张全部保住。逐车选择使用了留出图，代表本次审阅结果。按三视角同时达到正式指标并通过放置的标准，本次新增正式资产为零。[逐车三帧、权重与回归结果](../../outputs/vehiclegs/generalization/车型与实拍验收.md) · [四辆独立车的配对训练记录](../../outputs/vehiclegs/generalization/new/paired_fits.json)

## 2026-12-03 · 3DRealCar 缺少带骑手的两轮车和行人，可以用哪些公开资源预训练

这里按 VehicleGS 的用途理解预训练，即预先为一个具体对象拟合可独立加载、随后按轨迹放置的高斯资产。行人可从多机位同步实拍或带纹理的人体扫描开始。带骑手的两轮车可从真实道路轨迹提取人车整体，也可选用已有三维网格渲染环绕视图。此次查到的真实骑手道路数据主要是有限角度的观测，尚未核实有与 3DRealCar 同等采集条件的大规模人车环绕 RGB-D 数据集。[VehicleGS 单对象重建](vehiclegs/reconstruction/README.md)

- **真实骑手可从 nuScenes mini 开始。** 在 `vehicle.bicycle` 和 `vehicle.motorcycle` 中筛选 `cycle.with_rider`，再按 `instance_token` 聚合同一对象。官方要求把骑手和乘客都纳入车辆三维框，低速电助力车可归自行车，踏板摩托可归摩托车。官方 mini 教程列出 305 条带骑手的逐帧标注，同一对象会重复计数。六台相机环绕采集车，单个骑手实际看到了哪些面，需要逐轨检查。nuScenes 默认开放非商业使用，商用需另行授权。国内路口的补充来源是清华 V2X-Seq 的 SPD 顺序感知子集，车端和路端有图像、点云、标定和轨迹 ID，可从 `Cyclist`、`Motorcyclist` 和 `Pedestrian` 筛选。具体是否为双轮电动车、车上是否有人，以图像为准。SPD 原始数据的商用范围此次未核实。[nuScenes 官方与许可入口](https://www.nuscenes.org/) · [人车同框标注规则](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/instructions_nuscenes.md) · [mini 属性统计](https://www.nuscenes.org/public/tutorials/nuscenes_tutorial.html) · [V2X-Seq 样例与下载](https://github.com/AIR-THU/DAIR-V2X-Seq) · [SPD 字段与类别](https://github.com/AIR-THU/DAIR-V2X-Seq/blob/main/dataset/v2x-seq-spd/README.md)
- **行人实拍优先用 HuMMan-Recon，扩充固定姿态可用 THuman2.1。** HuMMan-Recon 公开的重建子集有 153 人、339 段动作，分包提供 Kinect 彩色图、深度、人体前景和相机参数。取同一人在同一时刻的多个机位可拟合一个固定姿态，并留出相机检查真实外观。数据采用 S-Lab 非商业许可。THuman2.1 提供约 2,500 个带纹理的人体扫描模型，需填写协议申请，限非商业研究，对外提供衍生数据需书面许可。核对网格的米制尺度与朝向后，可用已知相机渲染 RGB、掩码和相机轴向深度。这样留出的渲染视图衡量对扫描模型的拟合，真实道路外观仍需用实拍检查。[HuMMan 重建子集](https://caizhongang.com/projects/HuMMan/recon.html) · [HuMMan 分包下载](https://huggingface.co/datasets/caizhongang/HuMMan/tree/main/humman_release_v1.0_recon) · [S-Lab 许可](https://huggingface.co/datasets/caizhongang/HuMMan/blob/main/LICENSE) · [THuman2.1 扫描、申请与渲染说明](https://github.com/ytrock/THuman2.0-Dataset)
- **需要完整环绕的人车样例时，可先试一份网格。** 抽查的电助力自行车骑手和摩托车骑手均有车、人、贴图和下载入口，作者页标注 AI 生成，单件许可为 CC BY 4.0。适合在统一相机下验证人车一体的建模和放置，轮胎、辐条、脚踏、手与车把接触位置以及米制尺寸仍需核对。需要批量真人扫描时，HumanAlloy 的 Cycling 系列有带自行车的人物组合，标准可视化授权不含训练，具体资产范围和训练用途需另签数据许可。[电助力自行车和骑手](https://sketchfab.com/3d-models/rider-on-an-electric-bike-a91e6b559bda4bde9bfb51c442d9e428) · [摩托车和骑手](https://sketchfab.com/3d-models/motorcycle-with-rider-8d74b6b936da4905a70da602d6b003b5) · [HumanAlloy 骑行组合](https://humanalloy.com/products/basics_0016-cycling) · [HumanAlloy 训练许可](https://humanalloy.com/pages/license-3d-human-scan-data-for-ai-training)
- **真实道路留出可用 NVIDIA NuRec-AV-Object-Benchmark。** 官方 Part A 有 41 个骑手样本、330 个行人样本，按实例给出裁图、前景掩码、相机描述和保留视图，数据卡列为 CC BY 4.0。此次各抽查一个实例，两例各有一张输入和一张留出，均能读取输入 RGB、掩码和相机 JSON。骑手样例中自行车与人同框，但掩码填满了两个车轮内部，直接用它监督透明度会惩罚正确的轮内空隙。可用保留照片对照外观，轮辐等细节单独检查。[数据卡与划分](https://huggingface.co/datasets/nvidia/NuRec-AV-Object-Benchmark) · [抽查的骑手](https://huggingface.co/datasets/nvidia/NuRec-AV-Object-Benchmark/tree/main/Part_A/VRU_riders/0a3e073914a1794b) · [抽查的行人](https://huggingface.co/datasets/nvidia/NuRec-AV-Object-Benchmark/tree/main/Part_A/VRU_pedestrians/0162164680ec3d4c)

项目内建议先比较一条近距离、姿态稳定且从不同方位可见的骑手轨迹与一个同步拍摄的行人姿态。道路三维框用于定位，训练前另取人车整体前景，按曝光将相机与有效激光测点变换到对象局部米制坐标，稀疏测深只约束有回波的位置。跨步或踩踏会改变肢体相对位置，因此每份静态资产只合并姿态一致的观测。已发布的 ME 电动两轮车与骑手原型 `me_G0715` 可作对照，其一侧由对称推断补全。现有 RoadSceneGS 可装配两轮车，行人仍记为 `pending_unsupported_category`。本次核查了公开来源和小样，模型训练质量与场景放置效果仍待实验验证。[ME 二轮车原型](../../docs/项目说明/二轮车资产重建.md) · [当前场景装配](../../docs/项目说明/ME/08_冻结车辆资产的六路联合训练.md)

### 同日补充 · 分别制作带骑手两轮车与行人资产

用户确认采用专门的网络三维素材和同步人体采集，各制作一个固定姿态的独立对象。骑手采用 Andy Woodhead 的公路自行车与骑手网格，按 CC BY 4.0 保留署名和改动记录。轮胎外径假设为 0.68 米。30,000 点权重在同一网格的八个留出视角上均通过，最低前景 PSNR 为 30.10 dB，并通过三方位非单位尺度放置检查。该分数衡量高斯模型对原网格的还原。[骑手来源及尺度](../../outputs/vehiclegs/road_users/cyclist/source/attribution.json) · [骑手留出结果](../../outputs/vehiclegs/road_users/cyclist/evaluation/metrics.json)

行人采用 HuMMan-Recon 的 `p000455_a000986/000000`，遵循 S-Lab 非商业许可。先从七个训练机位取五个建模、两个比较方法，再用全部七个训练机位拟合 48,000 点权重。001、004、008 三台实拍相机的轮廓和深度全部达标，前景 PSNR 分别为 22.42、24.40、24.55 dB。001 尚差 0.58 dB，最终结果为两帧通过，行人保留为可独立回读的候选。ME 对行人的场景放置尚无对应实现。[训练侧比较](../../outputs/vehiclegs/road_users/pedestrian/development.json) · [行人留出结果](../../outputs/vehiclegs/road_users/pedestrian/evaluation/metrics.json) · [环绕预览与权重](../../outputs/vehiclegs/road_users/index.html)

### 同日补充 · 增加一份摩托车与骑手资产

用户进一步要求补齐摩托车或电瓶车骑手。本次采用 novusod 的低多边形摩托车与坐姿骑手网格《Low Poly Male Biker》，按 CC BY 4.0 保留署名、原始贴图及来源记录。保留原 glTF 的米制尺度，按前后轮胎接地点找平后得到宽、长、高 0.856 × 2.287 × 1.846 米。尺寸依据网格估计，尚无实车测量对照。[作者与模型](https://sketchfab.com/3d-models/low-poly-male-biker-f1a7290f39a44a7caa51ec87ac92cf86) · [来源及几何记录](../../outputs/vehiclegs/road_users/motorcycle/source/attribution.json)

30,000 点固定姿态权重由 48 个网格视角拟合。另设的八个视角全部通过，最低轮廓交并比 0.974、最低完整前景 PSNR 28.93 dB，各视角的光轴深度绝对误差中位数为 0.48–0.80 厘米。这些数字衡量对来源网格的还原。下游 `two_wheels` 类别的三方位非单位尺度放置也已通过。该资产与原公路自行车骑手、站姿行人一同收录在验收页。[摩托车逐视角结果](../../outputs/vehiclegs/road_users/motorcycle/evaluation/metrics.json) · [放置结果](../../outputs/vehiclegs/road_users/motorcycle/evaluation/placement.json) · [摩托车环绕与权重](../../outputs/vehiclegs/road_users/index.html#motorcycle)

### 2026-12-04 · 将三份权重发布到车辆资产库

按用户指定的目录，三份权重及其验收、来源和许可材料已发布至 `/data/vehicle_assets/road_users/`。公路自行车骑手和摩托车骑手以 `road_users_cyclist`、`road_users_motorcycle` 登记在根清单的 `assets`，可供 ME 两轮车匹配。站姿行人以 `road_users_pedestrian` 登记在 `candidate_assets`，保留 2/3 个实拍机位达标的验收结果和 S-Lab 非商业使用条件。它可独立加载，ME 中的行人放置仍待接入。[库内清单](/data/vehicle_assets/catalog.json) · [三份模型的发布页](/data/vehicle_assets/road_users/index.html)
