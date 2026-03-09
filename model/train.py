import os
import shutil
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from func import def_logger
from drugvit import Vit_global
from datasets import (
    load_data,
    c_create,
    create,
    img_init,
    create_train_val_test_split,
)
import drugvit_cfg as cfg
import numpy as np
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    median_absolute_error,
    max_error,
    explained_variance_score,
    mean_absolute_percentage_error,
)
from scipy.stats import pearsonr, spearmanr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUT_dir = cfg.OUT_dir
Save_NET_root = os.path.join(OUT_dir, "Model_save")
os.makedirs(OUT_dir, exist_ok=True)
os.makedirs(Save_NET_root, exist_ok=True)
logger = def_logger(os.path.join(OUT_dir, "log.txt"))

class DrugCellInteraction(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(64 + 64, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)
        self.act = nn.LeakyReLU(0.01)
        for l in (self.fc1, self.fc2, self.fc3):
            nn.init.kaiming_normal_(l.weight, nonlinearity="leaky_relu")

    def forward(self, x):
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        return self.fc3(x).squeeze(1)

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

def train(train_idx, val_idx, test_idx):
    for src in (
        "drugvit_cfg.py",
        "datasets.py",
        "train.py",
        "drugvit.py",
        "func.py",
    ):
        shutil.copy(os.path.join(BASE_DIR, src), OUT_dir)

    writer = SummaryWriter(log_dir=os.path.join(OUT_dir, "runs"))
    logger.info("Initializing model and data...")

    Net = Vit_global(
        input_dim=cfg.input_dim,
        block_size=cfg.block_size,
        block_num=cfg.block_num,
        embed_dim=cfg.embed_dim,
        net_depth=cfg.net_depth,
        out_dim=cfg.out_dim,
    ).to(cfg.device)

    model_c = MLP(1024, 512, 64).to(cfg.device)
    model = DrugCellInteraction(256).to(cfg.device)
    loss_fn = nn.SmoothL1Loss().to(cfg.device)

    img_init()

    idx_tr, lab_tr = load_data(train_idx)
    C_tr = c_create(train_idx)
    train_ds = TensorDataset(idx_tr, C_tr, lab_tr)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
    )

    idx_val, lab_val = load_data(val_idx)
    C_val = c_create(val_idx)
    val_ds = TensorDataset(idx_val, C_val, lab_val)
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(
        list(Net.parameters()) +
        list(model_c.parameters()) +
        list(model.parameters()),
        lr=cfg.LearningRate,
        weight_decay=0.05
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.98)

    best_r2 = -float("inf")
    logger.info("Starting training...")

    for epoch in range(cfg.iter_epoch):
        Net.train()
        model_c.train()
        model.train()

        for idx_X, C, L in train_loader:
            optimizer.zero_grad()
            X_est = Net(create(idx_X))
            C_feat = model_c(C)
            pred = model(torch.cat((X_est, C_feat), dim=1))
            loss = loss_fn(pred, L)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(Net.parameters(), 1.0)
            optimizer.step()

        Net.eval()
        model_c.eval()
        model.eval()

        all_preds, all_labels = [], []
        with torch.no_grad():
            for idx_X, C, L in val_loader:
                X_est = Net(create(idx_X))
                C_feat = model_c(C)
                pred = model(torch.cat((X_est, C_feat), dim=1))
                all_preds.append(pred.cpu().numpy())
                all_labels.append(L.cpu().numpy())

        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)

        val_r2 = r2_score(all_labels, all_preds)
        val_mae = mean_absolute_error(all_labels, all_preds)

        if val_r2 > best_r2:
            best_r2 = val_r2
            torch.save(
                {
                    "Net": Net.state_dict(),
                    "model_c": model_c.state_dict(),
                    "model": model.state_dict(),
                },
                os.path.join(Save_NET_root, "best_model.pth"),
            )
            logger.info(
                f"Epoch {epoch+1}/{cfg.iter_epoch}  "
                f"New best val R2={best_r2:.4f}, saved best_model.pth"
            )

        writer.add_scalar("Val/R2", val_r2, epoch)
        writer.add_scalar("Val/MAE", val_mae, epoch)
        scheduler.step()

    logger.info("Training complete. Testing best model...")
    test(test_idx)

def test(test_idx):
    Net = Vit_global(
        input_dim=cfg.input_dim,
        block_size=cfg.block_size,
        block_num=cfg.block_num,
        embed_dim=cfg.embed_dim,
        net_depth=cfg.net_depth,
        out_dim=cfg.out_dim,
    ).to(cfg.device)
    model_c = MLP(1024, 512, 64).to(cfg.device)
    model = DrugCellInteraction(256).to(cfg.device)

    ckpt = torch.load(
        os.path.join(Save_NET_root, "best_model.pth"),
        map_location=cfg.device,
    )
    Net.load_state_dict(ckpt["Net"])
    model_c.load_state_dict(ckpt["model_c"])
    model.load_state_dict(ckpt["model"])

    Net.eval()
    model_c.eval()
    model.eval()

    idx_te, lab_te = load_data(test_idx)
    C_te = c_create(test_idx)
    test_ds = TensorDataset(idx_te, C_te, lab_te)
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=True,
    )

    preds, labels = [], []
    with torch.no_grad():
        for idx_X, C, L in test_loader:
            X_est = Net(create(idx_X))
            C_feat = model_c(C)
            pred = model(torch.cat((X_est, C_feat), dim=1))
            preds.append(pred.cpu().numpy())
            labels.append(L.cpu().numpy())

    preds = np.concatenate(preds)
    labels = np.concatenate(labels)

    mse = mean_squared_error(labels, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(labels, preds)
    r2 = r2_score(labels, preds)
    evs = explained_variance_score(labels, preds)
    medae = median_absolute_error(labels, preds)
    maxae = max_error(labels, preds)
    mape = mean_absolute_percentage_error(labels, preds)
    pearson_corr, _ = pearsonr(labels, preds)
    spearman_corr, _ = spearmanr(labels, preds)

    logger.info("=== Test Results ===")
    header = f"{'Metric':<15}{'Value':>12}"
    sep = "-" * len(header)
    logger.info(header)
    logger.info(sep)
    logger.info(f"{'MSE (↓)':<15}{mse:>12.4f}")
    logger.info(f"{'RMSE (↓)':<15}{rmse:>12.4f}")
    logger.info(f"{'MAE (↓)':<15}{mae:>12.4f}")
    logger.info(f"{'R2 (↑)':<15}{r2:>12.4f}")
    logger.info(f"{'EVS (↑)':<15}{evs:>12.4f}")
    logger.info(f"{'MedAE (↓)':<15}{medae:>12.4f}")
    logger.info(f"{'MaxAE (↓)':<15}{maxae:>12.4f}")
    logger.info(f"{'MAPE (↓)':<15}{mape:>12.4f}")
    logger.info(f"{'Pearson (↑)':<15}{pearson_corr:>12.4f}")
    logger.info(f"{'Spearman (↑)':<15}{spearman_corr:>12.4f}")

if __name__ == "__main__":
    train_idx, val_idx, test_idx = create_train_val_test_split()
    train(train_idx, val_idx, test_idx)