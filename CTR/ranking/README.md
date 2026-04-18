## 排序模型
- `deepfm.py`：一阶 + FM 二阶 + DNN。
- `din.py`：兴趣注意力建模用户历史。
- `train.py`：训练 DeepFM / DIN，输出 `best.pt`。
- `eval.py`：DeepFM 与 DIN 融合评估，`alpha` 可调。
- `lora_finetune.py`：在 DIN 最后两层线性层加 LoRA 适配 (r=8, alpha=32)。

常用命令：
```bash
python ranking/train.py --model deepfm --data ./data/processed --exp logs/deepfm
python ranking/train.py --model din --data ./data/processed --exp logs/din
python ranking/eval.py --deepfm logs/deepfm/best.pt --din logs/din/best.pt --alpha 0.6
python ranking/lora_finetune.py --checkpoint logs/din/best.pt --exp logs/din_lora
```
