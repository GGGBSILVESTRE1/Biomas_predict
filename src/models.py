import torch.nn as nn
from torchvision import models
import torch
import numpy as np


class ModeloHibrido(nn.Module):
    def __init__(self, n_features_tabulares):
        super(ModeloHibrido, self).__init__()
        self.cnn = models.resnet18(pretrained=True)
        num_ftrs = self.cnn.fc.in_features
        self.cnn.fc = nn.Linear(num_ftrs, 128)

        self.tabular_net = nn.Sequential(
            nn.Linear(n_features_tabulares, 64),
            nn.ReLU(),
            nn.Linear(64, 32),  # Processamento dos dados tabulares
        )

        self.regressor = nn.Sequential(  # analise combinada tabular + imagem
            nn.Linear(128 + 32, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, image, tabular_data):
        x1 = self.cnn(image)
        x2 = self.tabular_net(tabular_data)
        combined = torch.cat((x1, x2), dim=1)
        return self.regressor(combined)


def train_model(
    model, train_loader, val_loader, criterion, optimizer, device, epochs=10
):
    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")

    for epoch in range(epochs):
        # --- FASE DE TREINO ---
        model.train()
        train_losses = []
        for images, features, labels in train_loader:
            images, features, labels = (
                images.to(device),
                features.to(device),
                labels.to(device),
            )

            optimizer.zero_grad()  # 1. Limpa o erro anterior
            outputs = model(images, features).squeeze()  # 2. Tenta prever
            loss = criterion(outputs, labels)  # 3. Calcula o erro
            loss.backward()  # 4. Descobre como melhorar
            optimizer.step()  # 5. Ajusta o modelo

            train_losses.append(loss.item())

        # --- FASE DE VALIDAÇÃO  ---
        model.eval()
        val_losses = []
        with torch.no_grad():
            for images, features, labels in val_loader:
                images, features, labels = (
                    images.to(device),
                    features.to(device),
                    labels.to(device),
                )
                outputs = model(images, features).squeeze()
                loss = criterion(outputs, labels)
                val_losses.append(loss.item())

        # --- REGISTRO DE HISTÓRICO ---
        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)

        print(
            f"Epoch {epoch + 1}/{epochs} | Treino: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f}"
        )

        # --- SALVANDO O MELHOR MODELO (Checkpoint) ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "melhor_modelo.pth")
            print("--> Modelo salvo com sucesso!")

    return history
