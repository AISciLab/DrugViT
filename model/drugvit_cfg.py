import torch
import time
import pandas as pd
import os

now_time = time.strftime("%Y-%m-%d-%H", time.localtime(time.time()))

def get_block_num(block_size):
    block_num = 320 // block_size
    if 320 % block_size != 0:
        block_num += 1
    return block_num

max_subfolders = 5
img_length = 66
data_length = None

block_size = 80
patch_size = 16
patch_num = block_size // patch_size
block_num = get_block_num(block_size)
batch_size = 64

drop_rate = 0.3
attn_drop_rate = 0.2
drop_path_rate = 0.2
input_dim = 5
embed_dim = 512
net_dim = 512
out_dim = 64
net_depth = 16
num_heads = 16

LearningRate = 3e-5
iter_epoch = 80
print_every = 1
save_every = 1

dtype_float = torch.float32
dtype_int = torch.int64
cuda_device = "0"
device = torch.device(f"cuda:{cuda_device}" if torch.cuda.is_available() else "cpu")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

OUT_dir = os.path.join(
    PROJECT_ROOT,
    "output",
    f"drugvit_b{block_size}_p{patch_size}_bs{batch_size}_{now_time}"
)