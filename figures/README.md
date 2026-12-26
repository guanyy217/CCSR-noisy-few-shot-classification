# CCSR 论文绘图复现

本目录包含英文稿的全部三张图。图 1 解释一次人为错标如何同时影响两类，图 2 分析开发集上的参数表现，图 3 比较相同任务上的 CPU 耗时。只重算统计量并绘图，不训练模型，不读取查询真值，不下载图片或其他数据。

## 运行

实测 Python 3.13.9，依赖版本见 requirements.txt。首次安装依赖后即可断网运行。已有这些包时可跳过安装。

```bash
python -m pip install -r requirements.txt
python reproduce.py --out out
```

所有输出写入指定目录。程序从脚本旁的 data 读取 CSV，也可在其他工作目录运行。建议每种模式使用不同的空输出目录。

| 对应图 | 输出文件名，不含扩展名 | 输入与入口 |
|---|---|---|
| 图 1 | pipeline-schematic，提供原始照片时为 pipeline | data/examples.csv、photo_inputs、pipeline、schematic |
| 图 2 左右两幅 | parameters | data/development.csv、parameter_statistics、parameters |
| 图 3 | runtime | data/timings.csv、runtime_statistics、runtime |

每幅图同时导出矢量排版 PDF 和 300 dpi PNG。默认优先使用已安装的 Times New Roman，也可加 `--font times` 明确要求该字体。没有这款字体时会自动改用 Matplotlib 自带的 STIXGeneral，也可用 `--font stix` 指定。字体差异会改变字形和文字宽度，不影响统计值。包内无字体文件。

## 图 1  如何复现论文中的两张照片

**默认命令只生成泳池与网球场的几何示意图。** 它适合练习构图，不是照片原图。若可使用原项目的资源，下载其中的 `figures/pipeline.pdf`，在本目录执行下列命令，将路径换成自己的文件位置。

```bash
python reproduce.py --out out-paper --photo-pdf ./inputs/pipeline.pdf
```

脚本只从该文件枚举两张 256 × 256 的嵌入图片，用每张图解码后的 RGB 像素 SHA-256 确认身份。它不导入原页、不渲染原图版面，也不读取原 PDF 的文字、字体或摆放位置。两张图片按校验值分别放在左、右。脚本写出新 PDF 后重新提取图片核验像素和位置。缺图或像素不一致时退出，不会自动用相似图替代。

也可自行从 [PatternNet 作者数据页](https://sites.google.com/view/zhouwx/dataset) 获取原件，按原文件名放入同一目录或其子目录，再运行下列命令。两条命令二选一。

```bash
python reproduce.py --out out-jpeg --photos ./inputs/PatternNet
```

| 位置 | 数据集中的相对路径 | 真实场景 | 例子里给出的标注 |
|---|---|---|---|
| 左 | images/swimming_pool/swimmingpool268.jpg | 游泳池 | 网球场 |
| 右 | images/tennis_court/tenniscourt626.jpg | 网球场 | 网球场 |

人为设置的是左图的训练标注，照片本身未作生成或修改。图示不表示数据集原始标注有误，也不展示分类器预测。examples.csv 的 index 是复现实验使用的零起始索引，同图确认以文件名和 rgb_sha256 为准。scene、example_label 记录真实场景和示例标注，caption、color 控制文字和颜色。

画布宽 250 pt、高 135 pt，原点在左上角。center_x_pt 指定照片中心横坐标，top_pt 为上边缘，side_pt 为边长。左右照片分别占据横坐标 13.5 至 112.5、137.5 至 236.5，纵坐标均为 18 至 117。标题和图下方文字的位置由 pipeline 控制。示意图内部的矩形、圆和线段在 schematic 中采用单位正方形坐标。画布坐标与拍摄地点的经纬度无关。

### 照片来源与使用范围

W. Zhou、S. Newsam、C. Li、Z. Shao，2018，[PatternNet: A benchmark dataset for performance evaluation of remote sensing image retrieval](https://doi.org/10.1016/j.isprsjprs.2018.01.004)，ISPRS Journal of Photogrammetry and Remote Sensing 145，197–209。[论文原文表 2](https://faculty.ucmerced.edu/snewsam/papers/Zhou_ISPRS18_Patternet.pdf#page=5) 按类别列出 Google Maps API 和 Google Earth 影像来源与空间分辨率。

作者数据页提供研究用下载和引用说明。未核实到可将这两张原始影像随代码公开再分发的授权，因此本目录不附照片、含照片的 PDF 或截图。使用者应在已有权限范围内使用本地输入，公开发表和再分发前另核对影像来源、许可及署名要求，参见 [Google 地理内容使用指南](https://about.google/brand-resource-center/products-and-services/geo-guidelines/)。本目录的代码许可不授予第三方影像权利。

## 图 2  从重复抽样算出两个面板

development.csv 保留 CCSR 开发集的全部 432 个参数组合，共 51,840 行。每行记录一次支持集抽样下的一个条件和一个配置。method 是配置编号，lam 为标注奖励，tau 为图像温度，gamma 为数量约束强度，beta 控制边惩罚的平滑程度，acc 是以百分数记录的平衡准确率。

数据列 dataset 为 AID 或 UCM（UC Merced），seed 为 101、202、303、404、505。shot 是每个类别抽取的支持图数，取 4、8、16。noise 分别用 flip_random 和 flip_confusion 表示均匀翻标与文本近邻翻标，rate 为 0.2 或 0.4。i 是原始条件编号。两个数据集、三种支持规模、两种噪声机制、两档噪声率形成 24 组，每组五次抽样。

- 对每组五次成绩求均值和样本标准差，标准差分母为 4。输出 conditions.csv 中图示切片的 288 组结果。
- 左图显示 24 个均值的算术平均，等价于 120 次准确率的均值。右图显示 24 个样本标准差的平均，单位为百分点。将 120 条记录混合求一次标准差会改变结果。
- search.csv 给出全部组合的统计量。选取开发集平均准确率最高的配置 d0526，固定 lam 为 10、tau 为 0.5，另两个参数按行列变化。grid.csv 保留这 12 个格子的未舍入统计量。两幅图都描边标出同一配置，选择依据为左图的开发准确率。
- 行依次为 gamma 取 0.5、2、8、32，列依次为 beta 取 0.25、1、4。右下角为 87.93% 和 1.52 个百分点。parameters 内的两套色阶分别按面板范围归一化，颜色深浅不可跨面板比较。单元格和数字均为可编辑的矢量对象。

## 图 3  从共同任务计算中位时间

timings.csv 为 NWPU、EuroSAT、PatternNet 三库各 20 次抽样，每次 12 个条件，共 720 个任务。dataset、seed、noise、rate、shot 共同定位一个任务，i 保留存档的条件编号。各时间列保留记录时的单位。

| 字段 | 图中配置 | 记录单位 |
|---|---|---|
| raw | ProKeR | 毫秒 |
| ccsr | CCSR | 毫秒 |
| Cleaner | CLIPCleaner 配合 TaskRes | 秒 |
| SimNL | SimNL | 秒 |
| CRoF-s | CRoF-s | 秒 |

missing 为 1 表示观测标签缺类，SimNL 跳过拟合。该行的 SimNL 时间是跳过分支的开销，不能当作正常拟合时间。五种方法共同排除这 24 个任务。excluded.csv 列出排除项。其余三个以秒记录的时间列乘以 1000 后统一为毫秒，matched-ms.csv 共 696 行。

按 shot 分组，分别对各方法的 216、240、240 个任务直接求中位数，输出 medians-matched.csv 的 15 个数。runtime 按图例顺序用蓝色实心、黄色正斜线和绿色反斜线标记三种支持规模。柱长使用未舍入数值，标注保留一位小数。CCSR 三个标签为 60.1、103.0、195.1 毫秒。

计时从缓存特征开始，覆盖拟合和查询预测。各实现和批次的主机、并发负载及计时细节存在差异。这里复算的是存档的单线程 CPU 耗时统计，不在当前机器重新计时，也不能据此推断其他硬件上的固定速度比。
