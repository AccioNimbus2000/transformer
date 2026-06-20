
# 实验4：基于 Transformer 的神经机器翻译

## 1. 实验目标
使用 PyTorch 构建 Transformer 编码器-解码器模型，完成中英神经机器翻译。实验指导书要求实现英语和汉语的相互转换，并使用 BLEU4 作为评价指标。

## 2. 数据准备
下载 NiuTrans sample-data 数据集：

https://github.com/NiuTrans/NiuTrans.SMT/tree/master/sample-data

推荐目录结构：

```text
transformer_nmt_exp4/
├── transformer_nmt.py
├── requirements.txt
└── data/
    └── sample-submission-version/
        ├── TM-training-set/
        │   ├── chinese.txt
        │   └── english.txt
        ├── Test-set/
        │   ├── Niu.test.txt
        │   └── Niu.test.reference
        └── Dev-set/
```

## 3. 安装依赖

```bash
pip install -r requirements.txt
```

## 4. 训练

中文翻译成英文：

```bash
python transformer_nmt.py \
  --data_dir data/sample-submission-version \
  --direction zh2en \
  --epochs 20 \
  --batch_size 64 \
  --d_model 256 \
  --num_layers 3
```

英文翻译成中文：

```bash
python transformer_nmt.py \
  --data_dir data/sample-submission-version \
  --direction en2zh \
  --epochs 20
```

电脑性能不足时，可以先调试：

```bash
python transformer_nmt.py --data_dir data/sample-submission-version --max_samples 5000 --epochs 2
```

## 5. 单句翻译测试

```bash
python transformer_nmt.py \
  --mode translate \
  --checkpoint best_transformer_nmt.pt \
  --sentence "我 是 学生 。"
```

注意：中文数据已经分词，输入句子最好也用空格分开。

## 6. 提高 BLEU4 的建议
1. 使用完整 199630 对训练数据。
2. epoch 设置为 20 到 40。
3. d_model 可以从 256 增大到 512。
4. num_layers 可以从 3 增大到 4 或 6。
5. max_vocab 不要设置太小。
