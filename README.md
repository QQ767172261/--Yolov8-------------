如何训练电力设备类数据集  Yolov8训练电网操作人员、防护用品识别检测数据集 通过训练的权重识别推理检测工牌 手套 操作杆 人员 电力检测器 错误佩戴的手套


@[toc]
以下文字及代码仅供参考学习使用。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6a77a04136c04f578cfa8c3f99492e82.png)
电网操作人员、防护用品识别检测数据集数据集
名称：电网操作人员、防护用品识别检测数据集
 图像数量：1800张
 标注对象：badge：工牌
gLove：手套
operatingbar：操作杆
person：人员
powerchecker：电力检测器
wrongglove：错误佩戴的手套
标注数量：badge：561个
gLove：1315个
operatingbar：648个
person：3341个
powerchecker：547个
wrongglove：3572个
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cc37ff1879ae412096e799910579b0b8.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/da6049fc131a45399d571f5b2029cf5e.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cf8f21a7e71541bfb66b086584d8a9df.png)
# 电网操作人员与防护用品识别检测 YOLOv8 训练

---

## 一、环境搭建

### 1. 安装CUDA驱动
```bash
# 查看当前CUDA版本
nvidia-smi

# 如果需要安装特定版本（以Ubuntu为例）
sudo apt-get install cuda-12-1
```

### 2. 安装Anaconda
```bash
# 下载Anaconda安装包
curl -O https://repo.anaconda.com/archive/Anaconda3-2023.07-Linux-x86_64.sh

# 安装Anaconda
bash Anaconda3-2023.07-Linux-x86_64.sh

# 初始化conda环境
source ~/.bashrc
```

### 3. 创建Python虚拟环境
```bash
# 创建新环境
conda create -n power_safety python=3.9
conda activate power_safety

# 安装PyTorch和YOLOv8依赖
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python pycocotools matplotlib numpy pandas openpyxl
```

---

## 二、数据准备

### 1. 数据集结构要求
你的数据集应组织成如下目录结构：

```
power_safety_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

> **注意**：你未提供训练集、验证集、测试集的划分比例。假设你将数据按照 **8:1:1** 的比例进行划分，即：
- 训练集：1440张
- 验证集：180张
- 测试集：180张

你可以使用以下脚本自动划分数据集：

```python
import os
import random
import shutil

def split_dataset(images_dir, labels_dir, output_dir, train_ratio=0.8, val_ratio=0.1):
    # 创建输出目录
    os.makedirs(os.path.join(output_dir, 'images', 'train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images', 'val'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images', 'test'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels', 'train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels', 'val'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels', 'test'), exist_ok=True)

    # 获取所有文件列表
    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    total = len(image_files)
    
    # 打乱顺序
    random.shuffle(image_files)
    
    # 划分索引
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    train_files = image_files[:train_end]
    val_files = image_files[train_end:val_end]
    test_files = image_files[val_end:]
    
    # 复制文件
    def copy_files(files, src_img_dir, src_lbl_dir, dst_img_dir, dst_lbl_dir):
        for file in files:
            base_name = os.path.splitext(file)[0]
            label_file = base_name + '.txt'
            
            src_img_path = os.path.join(src_img_dir, file)
            dst_img_path = os.path.join(dst_img_dir, file)
            shutil.copy(src_img_path, dst_img_path)
            
            src_lbl_path = os.path.join(src_lbl_dir, label_file)
            if os.path.exists(src_lbl_path):
                dst_lbl_path = os.path.join(dst_lbl_dir, label_file)
                shutil.copy(src_lbl_path, dst_lbl_path)
    
    # 复制各部分数据
    copy_files(train_files, images_dir, labels_dir, 
              os.path.join(output_dir, 'images', 'train'),
              os.path.join(output_dir, 'labels', 'train'))
    
    copy_files(val_files, images_dir, labels_dir,
              os.path.join(output_dir, 'images', 'val'),
              os.path.join(output_dir, 'labels', 'val'))
    
    copy_files(test_files, images_dir, labels_dir,
              os.path.join(output_dir, 'images', 'test'),
              os.path.join(output_dir, 'labels', 'test'))

# 使用示例
split_dataset(
    images_dir='original_images',
    labels_dir='original_labels',
    output_dir='power_safety_dataset'
)
```

---

## 三、创建 data.yaml 文件

在项目根目录下创建 `data.yaml` 文件：

```yaml
train: ./power_safety_dataset/images/train
val: ./power_safety_dataset/images/val
test: ./power_safety_dataset/images/test

nc: 7
names: ['badge', 'gLove', 'operatingbar', 'person', 'powerchecker', 'wrongglove']
```

---

## 四、模型训练

### 1. 下载YOLOv8预训练权重
```bash
# 下载YOLOv8s 模型（适合中等大小目标）
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt
```

### 2. 训练脚本（Python代码）

```python
from ultralytics import YOLO
import datetime

# 加载预训练模型
model = YOLO('yolov8s.pt')

# 获取当前时间作为训练标识
current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# 开始训练
results = model.train(
    data='data.yaml',
    epochs=150,
    imgsz=640,
    batch=16,
    name=f'power_safety_{current_time}',
    project='runs/power_safety',
    pretrained=True,
    optimizer='AdamW',  
    lr0=0.01,          
    lrf=0.01,          
    momentum=0.937,    
    weight_decay=0.0005,
    warmup_epochs=5,    
    box=0.05,           
    cls=0.5,            
    dfl=1.5,            
    hsv_h=0.015,        
    hsv_s=0.7, 
    hsv_v=0.4,
    degrees=15,         
    translate=0.1,      
    scale=0.5,          
    shear=0,            
    perspective=0.0001, 
    flipud=0.5,         
    fliplr=0.5,         
    mosaic=1.0,         
    mixup=0.2,          
    copy_paste=0.3,     
    close_mosaic=10,    
    verbose=True
)
```

---

## 五、模型验证

```python
# 加载最佳模型进行验证
best_model = YOLO('runs/power_safety/power_safety_20250630_100000/best.pt')  # 替换为实际路径

# 在验证集上评估模型性能
metrics = best_model.val()

# 打印主要指标
print(f"mAP@0.5-0.95: {metrics.box.map:.4f}")
print(f"mAP@0.5: {metrics.box.map50:.4f}")
print(f"Recall@max1: {metrics.box.recall[0]:.4f}")
print(f"Precision@max1: {metrics.box.precision[0]:.4f}")

# 可视化一些验证结果
results = best_model('power_safety_dataset/images/val/', stream=True)
for i, r in enumerate(results):
    if i < 5:  # 显示前5个验证结果
        r.plot()
        plt.show()
```

---

## 六、模型推理与测试

### 1. 单张图片推理：
```python
# 对单张图片进行推理
results = best_model('power_safety_dataset/images/val/example.jpg')

# 显示结果
results[0].plot()
plt.show()
```

### 2. 实时视频流检测：
```python
import cv2

# 打开摄像头或视频文件
cap = cv2.VideoCapture('video.mp4')  # 或者使用 0 表示默认摄像头

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    results = best_model(frame)
    annotated_frame = results[0].plot()
    
    cv2.imshow('Power Safety Detection', annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## 七、电力安全检测系统开发建议

### 系统功能模块设计：

| 模块 | 功能描述 |
|------|----------|
| 图像采集 | 支持摄像头、视频、图片输入 |
| 安全检测 | 检测工牌、手套、操作杆、人员、检测器、错误佩戴手套 |
| 报警提示 | 当检测到未佩戴防护装备时发出警告 |
| 结果记录 | 存储检测结果用于后续分析 |
| 报告生成 | 自动生成PDF格式的安全检测报告 |

### 示例系统类定义（简化版）：

```python
class PowerSafetyDetectionSystem:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.classes = ['badge', 'gLove', 'operatingbar', 'person', 'powerchecker', 'wrongglove']
        self.results_log = []

    def detect(self, input_path, output_dir=None):
        """支持图像、视频或摄像头"""
        if os.path.isdir(input_path):
            self._process_folder(input_path, output_dir)
        elif os.path.isfile(input_path):
            if input_path.lower().endswith(('.mp4', '.avi')):
                self._process_video(input_path, output_dir)
            else:
                self._process_image(input_path, output_dir)
        else:
            print("不支持的输入路径类型")

    def _process_image(self, img_path, output_dir):
        results = self.model(img_path)
        result = results[0]
        if output_dir:
            result.save(os.path.join(output_dir, os.path.basename(img_path)))
        self._log_result(result, os.path.basename(img_path))

    def _process_folder(self, folder_path, output_dir):
        for filename in os.listdir(folder_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                self._process_image(os.path.join(folder_path, filename), output_dir)

    def _process_video(self, video_path, output_dir):
        cap = cv2.VideoCapture(video_path)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = self.model(frame)
            result = results[0]
            if output_dir:
                result.save(os.path.join(output_dir, f"frame_{cap.get(cv2.CAP_PROP_POS_FRAMES)}.jpg"))
            self._log_result(result, f"frame_{cap.get(cv2.CAP_PROP_POS_FRAMES)}.jpg")
        cap.release()

    def _log_result(self, result, filename):
        for box, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
            self.results_log.append({
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'filename': filename,
                'object': self.classes[int(cls)],
                'confidence': float(conf),
                'bbox': [float(x) for x in box.tolist()]
            })

    def generate_report(self, report_path):
        df = pd.DataFrame(self.results_log)
        df.to_excel(report_path.replace(".pdf", ".xlsx"), index=False)
        # 这里可以添加生成PDF报告的逻辑...
        return df
```

---

## 八、优化建议

由于你的数据集中某些类别标注数量较多（如 `wrongglove: 3572`），而有些较少（如 `badge: 561`），建议：

1. **类别不平衡处理**
   - 在训练时设置类别权重（通过 `--class_weights` 参数）
   - 对样本较少的类别进行过采样增强（使用 Copy-Paste、MixUp 等技术）

2. **模型选择**
   - 小目标多：可尝试 YOLOv8n 或 YOLOv8s
   - 目标分布复杂：可尝试 YOLOv8m 或更高版本

3. **后处理优化**
   - 设置合适的置信度阈值（如 `conf=0.3~0.5`）
   - 调整 NMS 阈值（如 `iou=0.45`）

---

