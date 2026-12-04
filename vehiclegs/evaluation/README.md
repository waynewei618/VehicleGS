# 单车实拍验收

输入为同一采集的独立留出照片、目标前景、测量深度、实际相机和已冻结的直接重建权重。验收按完整采集键在正式库存中查找来源唯一对应的 HUGSIM 资产。命中时，原始权重从 `/data/realcar3d/<资产ID>/` 加载，紧凑参考由 `/data/vehicle_assets/catalog.json` 定位；其他采集在同一协议下评价直接训练模型。

## 单车检查

按[单车重建说明](../reconstruction/README.md)进入环境。将 `case_dir` 设为工作根下的“分卷/完整采集目录”。

```bash
python -m vehiclegs.evaluation "$case_dir" --gpu 0
python -m vehiclegs.evaluation.placement "$case_dir/direct" --gpu 0
```

同车参考使用训练侧环绕视角的前景轮廓、RGB 和可信米制深度完成刚体配准。完整模型和压缩模型共用同一变换与单位尺度；所有留出相机使用固定配准和源曝光。权重的 `asset_native` 球谐仍按原模型观察方向求色。HUGSIM 原训练实拍帧划分未知，本次比较衡量已发布权重配准至当前采集后的外观与几何。

留出轮廓取已匹配来源照片的官方部件标签并集，或在该张实拍上独立以框、正负点提示 SAM，并对照实拍修正和复核边界的补充轮廓。逐帧记录使用的标签来源，分别为 `official_parts` 与 `supplementary_silhouette`。采集预处理中的跨帧预测仅用于训练。轮廓 IoU 使用渲染透明度至少 0.5 的区域。前景 PSNR 统计完整标注前景，漏渲染的像素按黑色计算。深度绝对误差以相机光轴方向的米制深度为准，在可信实测与有效渲染重叠前景取中位数，同时报告参与像素数和预测覆盖率。每张留出图均须达到 IoU ≥ 0.90、前景 PSNR ≥ 23 dB、深度中位绝对误差 ≤ 0.10 米。缺少可信重叠深度的该帧不能通过。

`evaluation/metrics.json` 保存逐帧指标和模型判定，`evaluation/comparison.jpg` 并列实拍与实际参加本车比较的模型。存在同车 HUGSIM 参考时，`evaluation/registration.json` 保存对应训练帧、配准残差及冻结变换。`direct/placement.json` 单独记录 RoadSceneGS 实际回读权重、非单位尺度与非平凡旋转放置后三方位轮廓和球谐颜色一致性。有正式语义映射的车辆按真实类别参与放置；其余记录 `unsupported`。训练完成、实拍质量和可在 ME 中放置分别判断。

## 车型汇总

工作根的 `representatives.json` 指定各组的完整采集键、预算和同车参考。各车完成单车检查后，可生成覆盖整份清单的汇总。

```bash
python -m vehiclegs.evaluation.overview /workspace/RoadSceneGS/outputs/vehiclegs
```

`车型验收汇总.md` 和 `overview.json` 记录逐车型最弱视角的指标、训练完成情况、同车参考及 ME 放置状态，并指向各车的照片、标注来源和逐帧评价。`overview.jpg` 展示每组前景 PSNR 最低的同一留出视角的实拍与直训渲染。如果留存了绑定本次训练清单的逐车 `evaluation/visual_review.json`，汇总也会列出看板复核观察。有同车参考的车型另报三种模型在相同帧的前景 PSNR 中位数及逐帧胜出数。总体中位数合并所有配对帧后计算。新评估把训练记录和准备清单的摘要写入逐帧报告，汇总时再次核对；H6 复用先前核验的两份清单及留出照片。

## 低于 19 dB 的实拍调查

筛查使用冻结直训模型逐帧的前景 PSNR。任一留出图低于 19 dB 的车型进入优化范围。调查将完整标注前景的 RGB 平方误差分解为漏渲染、距轮廓不超过 5 像素的已覆盖区域和其余已覆盖内部像素。另在固定的内部采样像素上量化 RGB 通道平均偏差与小幅平移可解释的误差。正式分数始终使用原照片及其相机。使用新增开发实拍选择训练方法，冻结后再评原始留出。

```bash
work=/workspace/RoadSceneGS/outputs/vehiclegs
python -m vehiclegs.evaluation.psnr baseline "$work" --gpu 0
python -m vehiclegs.evaluation.psnr candidate "$work" --group forklift --gpu 0
python -m vehiclegs.evaluation.psnr report "$work"
```

候选权重位于 `psnr19/<采集键>/direct/`。案例目录有新的 `prepared/` 时自动读取，也可用 `--prepared` 指定。评估先核对开发阶段冻结的 `psnr19/selection.json` 中的配方、准备清单、点数预算，再逐帧核对新旧资料中的照片、轮廓、深度、相机内参和源世界位姿。有下游车型映射的候选实际执行 ME 放置检查。每辆新候选生成配对看板和逐帧 JSON，三视角均达 19 dB 的原模型复用既有权重和放置记录。报告分别统计低分帧跨线、原达线帧回落和正式准入三项指标，并保留同一采集的 HUGSIM 对照。[调查与优化](../../../../outputs/vehiclegs/psnr19/调查与优化.md) · [全部 48 帧](../../../../outputs/vehiclegs/psnr19/results.json)

固定相机复验另存为 `fixed_camera_results.json`，每个车型给出本次采用的实际权重相对路径。新增六张实拍上从头配对拟合的结果与原 48 张的回顾性对照分别统计。两次对照共用正式验收定义，权重只存放在实验工作区。[固定相机复验](../../../../outputs/vehiclegs/psnr19/固定相机复验.md)

## 全视幅回归与独立新车

在 `generalization/selection.json` 冻结通用配方后，按采集键逐车复验。原代表使用原准备资料、相同点数预算，比较原权重、上一轮整车采用的权重与通用权重。独立新车由 `generalization/new/cases.json` 预先记录采集、留出及相邻隔离帧。每辆新车用同一份准备资料、同一预算分别拟合原配方与冻结的通用配方。

```bash
work=/workspace/RoadSceneGS/outputs/vehiclegs
python -m vehiclegs.evaluation.generalization "$work" --case '0-200/2024_07_01_14_11_39' --gpu 0
python -m vehiclegs.evaluation.generalization_report "$work"
```

单车命令对照各权重的训练清单、相机原位姿、实拍 RGB、目标轮廓及实测深度，用 ME 放置入口独立回读每份有下游映射的权重。输出目录为 `generalization/<采集键>/evaluation/`，独立新车在 `generalization/new/<采集键>/evaluation/`。逐帧 JPEG 并列同一视角的实拍、原、上一轮和通用模型。每张图包含黑底、白底、轮廓差异以及按相同实拍坐标放大的车内及车外窗口。轮廓差异用绿色标出标注、橙色标出超出标注的可见像素、粉色标出相对原模型新增的可见外溢、蓝色标出漏掉的前景。独立新车的上一轮权重列留空。

`comparison.json` 保存全视幅外溢（透明度至少 0.5 的标注外像素）、远处透明度（距标注超过 5 像素的全部透明度之和）、漏掉的前景，以及宽度 5 像素的轮廓内带漏掉比例，并保留原 PSNR、IoU 及有效深度误差定义。全幅与局部图同时用于判断悬浮块、半透明拉丝、外缘膨胀与丢失的部件。

人工按每张图记录观察，并在 `visual_review.json` 中填写唯一整车采用权重和理由，绑定所审模型的训练清单摘要。汇总命令检查所有帧有记录，并拒绝采用已判定产生新增可见退化的通用权重。`generalization/车型与实拍验收.md` 和 `generalization/results.json` 分开统计原代表与独立新车，保留每个车型的采用权重和三张审阅图。新栏板货车同时充当独立新车和车型代表，总数只计一次。
