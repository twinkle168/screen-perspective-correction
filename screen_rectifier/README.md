# 手机拍屏自动矫正

本程序不使用鼠标选点，也不保存任何针对某张照片写死的角点。每次运行都会：

1. 用边缘、亮度阈值和亮度边界生成多组候选区域；
2. 从候选轮廓中自动拟合凸四边形；
3. 用面积、填充率、内部亮度及屏幕边界对比度评分；
4. 通过四点单应性矩阵执行一次透视矫正，输出 4:3 图像。

## PyCharm 运行

1. 用 PyCharm 打开仓库根目录。
2. `Settings > Project > Python Interpreter` 选择 Python 3.10 或更高版本。
3. 在 PyCharm Terminal 中执行 `pip install -r screen_rectifier/requirements.txt`。
4. 配置 Python 运行项：
   - Script path: `screen_rectifier/main.py`
   - Working directory: 仓库根目录
   - Parameters: `sample/input.jpg --debug`
5. 运行后查看 `output/rectified.png` 和
   `output/detected_screen.png`。

命令行等价写法：

```powershell
python screen_rectifier/main.py sample/input.jpg --debug
```

## 可选：相机标定（A+ 加分）

用同一手机拍摄至少 10～20 张清晰的棋盘格照片，拍摄时改变远近和倾斜角度，
但所有照片保持同一分辨率。

```powershell
python screen_rectifier/calibrate_camera.py calibration_photos --columns 9 --rows 6
python screen_rectifier/main.py sample/input.jpg --camera camera_calibration.npz --debug
```

`--columns` 和 `--rows` 填棋盘格内部角点数，不填黑白方块数。例如 10×7 个方块
通常是 9×6 个内部角点。标定会把镜头径向/切向畸变校正与屏幕单应性矫正串联，
比只在二维图像里套用旋转、错切更完整。

## 为什么单应性可视为三维变形

平面屏幕上的点记为 `X=[X,Y,1]^T`，相机成像点记为 `x`，针孔相机模型给出
`x ~ K [r1 r2 t] X`。因此整个屏幕在图像中的变形可由一个 3×3 单应性矩阵
`H` 表示。`cv2.getPerspectiveTransform` 用四组角点求出 `H`，
`cv2.warpPerspective` 再把它映射到标准矩形。这同时包含投影、旋转、平移、
缩放、错切，而不是把几种二维操作简单拼接。

若需要进一步获得 A+ 效果，可以先用棋盘格标定相机，对内参矩阵 `K` 和畸变
系数 `dist` 调用 `cv2.undistort`，再进行上述单应性矫正。这样同时处理镜头畸变
和屏幕平面的三维透视。

## 内容形状保护

- 只做一次几何重采样，避免反复旋转导致文字边缘退化。
- 用投影变换而非局部拉伸、网格扭曲，直线仍映射为直线。
- 先在 2 倍目标分辨率下双三次采样，再用面积插值缩小，降低锯齿。
- 目标尺寸严格为 4:3，例如 1600×1200。
- 默认不修改颜色，避免增强处理造成文字和图案颜色失真。

## 自动分割失败的排查

程序找不到可靠四边形时会明确报错，不会退回鼠标选点。应优先检查：

- 屏幕四边是否都在画面内；
- 屏幕边框是否严重反光、被遮挡；
- 照片是否过度模糊；
- 是否出现比屏幕更大的相近矩形（例如整块白墙）。

可以使用 `--debug` 查看掩膜和最终四边形。若场景变化很大，应增加样本并调整
`screen_detector.py` 中候选评分权重，而不是写死角点。
