# 基于InternLV2-2B的食谱模型


## 项目简介

日常生活中，当我们看到一道美味的菜肴时，我们可能也想尝试去做这道菜，但是我们不知道它的具体流程。

本项目名为中华食谱大模型，旨在根据用户提供的食物图片为用户提供合适的食谱，帮助用户更好地做菜，降低做菜的门槛。

我们基于网上搜集到的食谱数据，构建一个食谱多模态大模型，我们期望它能达到以下效果：

- 根据图片生成食谱
- 根据食品名称生成食谱
- 食品识别

## 技术架构

目前项目主要基于上海人工智能实验室的开源模型InternVL2-2B，使用的数据来自美食天下食谱网站，通过爬取它们的数据集构建用于模型训练的指令微调数据集。使用XTuner对模型进行Lora微调，可视化界面使用streamlit实现。

## 使用指南

### 1. 数据准备

- 从[美食天下](https://www.meishichina.com/)爬取食谱网站：```python data_url_data.py```
- 从爬取的食谱网站下载数据，包括图片，食材，步骤：```python download_data.py```
- 因为有些图片无法使用，对数据进行一次过滤：```python filter_data.py```
- 生成指令微调数据集，根据图片回答名称、食材、食谱：```python construct_instruct_data.py```
### 2. 指令数据微调
（1）首先下载对应的模型：
```python
import os

# 设置环境变量
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 下载模型
os.system('huggingface-cli download --resume-download OpenGVLab/InternVL2-2B --local-dir /root/model/InternVL2-2B')

```
（2）然后复制对应的配置文件：
```shell
xtuner copy-cfg internvl_v2_internlm2_2b_lora_finetune .
```

（3）然后修改配置文件信息，主要修改要微调的模型以及数据集位置：
```python
path = '/root/model/InternVL2-2B'

# Data
data_root = '/root/data/MeiShiTianXia/'
data_path = data_root + 'instruction_dataset.json'
image_folder = data_root
```
（4）然后执行微调命令：
```shell
NPROC_PER_NODE=1 xtuner train 配置文件 --deepspeed deepspeed_zero1
```

（5）最后合并Lora权重：
```
python3 /root/Project/InternLM/code/XTuner/xtuner/configs/internvl/v1_5/convert_to_official.py ./internvl_v2_internlm2_2b_lora_finetune_copy.py /root/Project/ReceipeLLM/work_dirs/internvl_v2_internlm2_2b_lora_finetune_copy/iter_14210.pth /root/Project/ReceipeLLM/InternVL2-2B-Receipe/
```

（6）预训练权重：通过网盘分享的文件：iter_14210.pth
链接: https://pan.baidu.com/s/15vi9ESb8mjON3i3DDzEraA 提取码: 246f

### 3. 可视化

使用命令```streamlit run web_demo.py```

## 😘鸣谢

参考https://github.com/lzl2040/RecipeLLM?utm_source=chatgpt.com
