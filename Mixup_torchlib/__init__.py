# 共通関数定義
# Apache License Version 2.0
# https://www.apache.org/licenses/LICENSE-2.0.html

# ReadMe
README = "Common Library for PyTorch\nAuthor: M. Akaishi"

import japanize_matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch import tensor
from torch.utils.data import DataLoader, Dataset
from torchviz import make_dot
from tqdm.notebook import tqdm


# 損失関数値計算用
def eval_loss(loader, device, net, criterion):

    # DataLoaderから最初の1セットを取得する
    for images, labels in loader:
        break

    # デバイスの割り当て
    inputs = images.to(device)
    labels = labels.to(device)

    # 予測値の計算
    outputs = net(inputs)

    #  損失値の計算
    loss = criterion(outputs, labels)

    return loss


# --- Mixup 関数 ---
def mixup_data(x, y, alpha=0.4):
    """Returns mixed inputs, pairs of targets, and lambda"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup 用損失関数"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# --- Fit 関数（Mixup 対応版） ---
def fit(
    net,
    optimizer,
    criterion,
    num_epochs,
    train_loader,
    test_loader,
    device,
    history,
    scheduler=None,
    mixup_alpha=0.4,  # Mixup α
):
    base_epochs = len(history)

    for epoch in range(base_epochs, num_epochs + base_epochs):
        # 精度計算用
        n_train_acc, n_val_acc = 0, 0
        train_loss, val_loss = 0, 0
        n_train, n_test = 0, 0

        # --- 訓練フェーズ ---
        net.train()
        for inputs, labels in tqdm(train_loader):
            batch_size = labels.size(0)
            n_train += batch_size

            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            # --- Mixup 適用 ---
            inputs, targets_a, targets_b, lam = mixup_data(
                inputs, labels, alpha=mixup_alpha
            )

            # 予測
            outputs = net(inputs)

            # Mixup 損失
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_size

            # 精度は参考値として targets_a を使用
            predicted = torch.max(outputs, 1)[1]
            n_train_acc += (predicted == labels).sum().item()

        # --- 評価フェーズ ---
        net.eval()
        with torch.no_grad():
            for inputs_test, labels_test in test_loader:
                batch_size_test = labels_test.size(0)
                n_test += batch_size_test

                inputs_test = inputs_test.to(device)
                labels_test = labels_test.to(device)

                outputs_test = net(inputs_test)
                loss_test = criterion(outputs_test, labels_test)

                val_loss += loss_test.item() * batch_size_test
                predicted_test = torch.max(outputs_test, 1)[1]
                n_val_acc += (predicted_test == labels_test).sum().item()

        # --- 平均損失・精度計算 ---
        avg_train_loss = train_loss / n_train
        avg_val_loss = val_loss / n_test
        train_acc = n_train_acc / n_train
        val_acc = n_val_acc / n_test

        print(
            f"Epoch [{epoch+1}/{num_epochs+base_epochs}], "
            f"loss: {avg_train_loss:.5f}, acc: {train_acc:.5f}, "
            f"val_loss: {avg_val_loss:.5f}, val_acc: {val_acc:.5f}"
        )

        if scheduler:
            scheduler.step()

        # --- 記録更新 ---
        item = np.array([epoch + 1, avg_train_loss, train_acc, avg_val_loss, val_acc])
        history = np.vstack((history, item))

    return history


# 学習ログ解析
def evaluate_history(history):
    # 損失と精度の確認
    print(f"初期状態: 損失: {history[0,3]:.5f} 精度: {history[0,4]:.5f}")
    print(f"最終状態: 損失: {history[-1,3]:.5f} 精度: {history[-1,4]:.5f}")

    num_epochs = len(history)
    if num_epochs < 10:
        unit = 1
    else:
        unit = num_epochs / 10

    # 学習曲線の表示 (損失)
    plt.figure(figsize=(9, 8))
    plt.plot(history[:, 0], history[:, 1], "b", label="訓練")
    plt.plot(history[:, 0], history[:, 3], "k", label="検証")
    plt.xticks(np.arange(0, num_epochs + 1, unit))
    plt.xlabel("繰り返し回数")
    plt.ylabel("損失")
    plt.title("学習曲線(損失)")
    plt.legend()
    plt.show()

    # 学習曲線の表示 (精度)
    plt.figure(figsize=(9, 8))
    plt.plot(history[:, 0], history[:, 2], "b", label="訓練")
    plt.plot(history[:, 0], history[:, 4], "k", label="検証")
    plt.xticks(np.arange(0, num_epochs + 1, unit))
    plt.xlabel("繰り返し回数")
    plt.ylabel("精度")
    plt.title("学習曲線(精度)")
    plt.legend()
    plt.show()


# イメージとラベル表示
def show_images_labels(loader, classes, net, device):

    # DataLoaderから最初の1セットを取得する
    for images, labels in loader:
        break
    # 表示数は50個とバッチサイズのうち小さい方
    n_size = min(len(images), 50)

    if net is not None:
        # デバイスの割り当て
        inputs = images.to(device)
        labels = labels.to(device)

        # 予測計算
        outputs = net(inputs)
        predicted = torch.max(outputs, 1)[1]
        # images = images.to('cpu')

    # 最初のn_size個の表示
    plt.figure(figsize=(20, 15))
    for i in range(n_size):
        ax = plt.subplot(5, 10, i + 1)
        label_name = classes[labels[i]]
        # netがNoneでない場合は、予測結果もタイトルに表示する
        if net is not None:
            predicted_name = classes[predicted[i]]
            # 正解かどうかで色分けをする
            if label_name == predicted_name:
                c = "k"
            else:
                c = "b"
            ax.set_title(label_name + ":" + predicted_name, c=c, fontsize=20)
        # netがNoneの場合は、正解ラベルのみ表示
        else:
            ax.set_title(label_name, fontsize=20)
        # TensorをNumPyに変換
        image_np = images[i].numpy().copy()
        # 軸の順番変更 (channel, row, column) -> (row, column, channel)
        img = np.transpose(image_np, (1, 2, 0))
        # 値の範囲を[-1, 1] -> [0, 1]に戻す
        img = (img + 1) / 2
        # 結果表示
        plt.imshow(img)
        ax.set_axis_off()
    plt.show()


# PyTorch乱数固定用


def torch_seed(seed=123):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms = True
