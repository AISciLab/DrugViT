import os
import torch
import pandas as pd
import cv2 as cv
import numpy as np
from sklearn.decomposition import KernelPCA
from sklearn.preprocessing import StandardScaler
import drugvit_cfg as cfg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

JCP_FOLDER_PATH = os.path.join(DATA_DIR, "Microscopy image")
DRUG_RESPONSE_PATH = os.path.join(DATA_DIR, "DrugResponse.csv")
EXPRESSION_PROFILES_PATH = os.path.join(DATA_DIR, "Expression profiles.csv")

dict376 = {}
folder_names = [item for item in os.listdir(JCP_FOLDER_PATH) if os.path.isdir(os.path.join(JCP_FOLDER_PATH, item))]
folder_to_num = {folder: i for i, folder in enumerate(folder_names)}

def img_init():
    for item in folder_names:
        item_path = os.path.join(JCP_FOLDER_PATH, item)
        item_num = folder_to_num[item]
        select_path = os.path.join(item_path, "select")
        if os.path.isdir(select_path):
            imag = torch.zeros(5, 320, 320)
            channel_names = ["AGP", "DNA", "ER", "Mito", "RNA"]
            for channel_index, channel in enumerate(channel_names):
                file_path = os.path.join(select_path, f"{channel}.tiff")
                if os.path.exists(file_path):
                    img = cv.imread(file_path, cv.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = img / 255.0
                        img = torch.from_numpy(img).float()
                        imag[channel_index] = img
            dict376[item_num] = imag.to(device=cfg.device)

def create(index_X):
    X = torch.zeros(cfg.batch_size, 5, 320, 320, device=cfg.device)
    for img_count in range(cfg.batch_size):
        key = index_X[img_count].int().item()
        X[img_count] = dict376[key]
    return X

def c_create(data_index):
    C = torch.zeros(len(data_index), 1024, device=cfg.device)
    df_3 = pd.read_csv(DRUG_RESPONSE_PATH)
    gene_expression_df = pd.read_csv(EXPRESSION_PROFILES_PATH, low_memory=False)
    
    X_sub = gene_expression_df.iloc[:, 8:]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sub)
    kpca = KernelPCA(n_components=1024, kernel="rbf", gamma=0.01, random_state=42)
    X_pca = kpca.fit_transform(X_scaled)
    X_tensor = torch.tensor(X_pca, dtype=cfg.dtype_float).to(cfg.device)

    dict_cell = {row["cell_line_display_name"]: X_tensor[index] for index, row in gene_expression_df.iterrows()}

    for count, i in enumerate(data_index):
        value = df_3.iloc[i]["cell_line_display_name"]
        C[count] = dict_cell[value]
    return C

def load_data(data_index):
    df_data = pd.read_csv(DRUG_RESPONSE_PATH)
    index_X = torch.zeros(len(data_index), device=cfg.device)
    L = torch.zeros(len(data_index), device=cfg.device)

    for i, idx in enumerate(data_index):
        row = df_data.iloc[idx]
        index_X[i] = folder_to_num[row.Metadata_JCP2022]
        L[i] = row.label

    return index_X, L

def create_train_val_test_split():
    df = pd.read_csv(DRUG_RESPONSE_PATH)
    all_idx = df.index.tolist()
    np.random.seed(0)
    np.random.shuffle(all_idx)

    n = len(all_idx)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)

    train_indices = all_idx[:n_train]
    val_indices = all_idx[n_train:n_train + n_val]
    test_indices = all_idx[n_train + n_val:]

    print(f"Train set size: {len(train_indices)}")
    print(f"Validation set size: {len(val_indices)}")
    print(f"Test set size: {len(test_indices)}")

    return train_indices, val_indices, test_indices