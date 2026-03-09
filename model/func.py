import logging
import drugvit_cfg as cfg
from torch.nn.functional import pad as F_pad
import torch
import os


def input_padding(x):
    batch_size, channel, height_in, width_in = x.shape
    height_out = cfg.block_num * cfg.block_size
    width_out = cfg.block_num * cfg.block_size
    if height_out != height_in or width_out != width_in:
        x = F_pad(x, (0, width_out - width_in, 0, height_out - height_in))
    return x


def out_unpadding(x):
    height_out = 320
    width_out = 320
    x = x[:, :, :height_out, :width_out]
    return x


def def_logger(path):
    LOGGING_LEVEL = logging.DEBUG
    logger = logging.getLogger(__name__)
    logger.setLevel(level=LOGGING_LEVEL)

    handler = logging.FileHandler(path)
    handler.setLevel(LOGGING_LEVEL)
    formatter = logging.Formatter("%(asctime)s--->>>%(message)s", "%Y/%m/%d--%H:%M:%S")
    handler.setFormatter(formatter)
    console = logging.StreamHandler()
    console.setLevel(LOGGING_LEVEL)
    console.setFormatter(formatter)

    logger.addHandler(handler)
    logger.addHandler(console)

    return logger

