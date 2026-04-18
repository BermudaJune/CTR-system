# -*- coding: utf-8 -*-
# 模块作用：提供统一的实验指标与配置记录工具，便于后续简历量化结果。
# 输入：字典格式的指标与配置数据，输出：写入 logs/metrics.csv 与控制台日志。
# 核心原理：使用 loguru 进行结构化日志；CSV 以追加模式写入，字段自动合并。

import csv
import os
from datetime import datetime
from typing import Dict, Any

try:
    from loguru import logger
except Exception:  # 兼容无 loguru 环境，降级为标准输出
    class _DummyLogger:
        def info(self, msg):
            print(msg)

        def remove(self, *args, **kwargs):
            return None

        def add(self, *args, **kwargs):
            return None

    logger = _DummyLogger()


LOG_PATH = os.environ.get("LOG_PATH", "logs/metrics.csv")


def setup_logger():
    """Configure loguru format once."""
    try:
        logger.remove()
        logger.add(
            sink=lambda msg: print(msg, end=""),
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level}</level> | {message}",
        )
    except Exception:
        pass


def log_metrics(payload: Dict[str, Any], log_path: str = LOG_PATH):
    """
    记录指标到 CSV；不存在则创建表头。
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    payload = {"timestamp": datetime.utcnow().isoformat(), **payload}

    # 控制台
    logger.info(payload)

    # CSV 追加
    fieldnames = list(payload.keys())
    file_exists = os.path.isfile(log_path)
    with open(log_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(payload)


setup_logger()
