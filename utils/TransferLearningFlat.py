import os
import copy
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm.auto import tqdm
from torchvision import transforms
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, balanced_accuracy_score, f1_score
from torchvision import models
from torchvision.models import ResNet50_Weights, DenseNet121_Weights, Inception_V3_Weights, EfficientNet_B0_Weights, EfficientNet_B7_Weights, EfficientNet_V2_L_Weights, ViT_B_16_Weights, Swin_T_Weights, Swin_S_Weights, Swin_B_Weights


class CustomTissue2DCNN(nn.Module):
    """
    Small 2D CNN for 2.5D tissue-map input.

    Expected input:
        [B, in_channels, H, W]

    Example:
        in_channels = 12
        because 4 modalities x 3 slices = 12 channels
    """

    def __init__(self, in_channels=12, num_classes=2, dropout=0.3):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 224 -> 112

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 112 -> 56

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 56 -> 28

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # Global pooling
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward_features(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return x
    
    def forward(self, x):
        x = self.forward_features(x)
        x = self.classifier(x)
        return x

class TransferLearningModel(nn.Module):
    def __init__(self, classes, model_name, device='cuda' if torch.cuda.is_available() else 'cpu', learning_rate=0.001, data_augmentation=False, scenario=None, sub_scenario=None, final_evaluation=False, dropout=0.4, class_weights=None, in_channels=3):
        '''
        A transfer learning model wrapper for classification tasks using pretrained deep learning models.

        Attributes:
            classes (list): The classes for classification.
            model_name (str): The name of the pretrained model.
            device (str): Specifies whether to run the model on 'cuda' (GPU) or 'cpu'.
            learning_rate (float): The initial learning rate for training.
            data_augmentation (bool): Whether to apply data augmentation during training.
            fine (bool): Determines if the model is for the coarse or fine hierarchical level.
            scenario (int): Defines which scenario is used for training.
            flat (bool): Indicates whether the model is used for the flat classification scenario.
        '''
        super().__init__()
        self.classes = classes
        self.device = device
        self.model_name = model_name
        self.data_augmentation = data_augmentation
        self.model = None
        self.weight_file_name = None
        self.scenario = scenario
        self.sub_scenario = sub_scenario
        self.final_evaluation = final_evaluation
        self.dropout = dropout
        self.in_channels = in_channels
        self.head_keywords = []
        if self.model_name == "resnet":
            self.model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)   
        elif self.model_name == "densenet":
            self.model = models.densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
        elif self.model_name == "efficientnet":
            self.model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        elif self.model_name == "efficientnet2":
            self.model = models.efficientnet_b7(weights=EfficientNet_B7_Weights.IMAGENET1K_V1)
        elif self.model_name == "efficientnet3":
            self.model = models.efficientnet_v2_l(weights=EfficientNet_V2_L_Weights.IMAGENET1K_V1)
        elif self.model_name == "vit":
            self.model = models.vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        elif self.model_name == "swin":
            self.model = models.swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
        elif self.model_name == "swin_s":
            self.model = models.swin_s(weights=Swin_S_Weights.IMAGENET1K_V1)
        elif self.model_name == "swin_b":
            self.model = models.swin_b(weights=Swin_B_Weights.IMAGENET1K_V1)
        elif self.model_name == "custom_2d_cnn":
            self.model = CustomTissue2DCNN(
                in_channels=self.in_channels,
                num_classes=len(self.classes),
                dropout=self.dropout,
            )
            self.head_keywords = ["classifier"]
        else:
            raise ValueError(f"Model '{self.model_name}' is not supported.")
        if self.model_name != "custom_2d_cnn":
            self._adapt_input_channels()
            self._replace_classifier_head()
            self._freeze_backbone()
        else:
            for param in self.model.parameters():
                param.requires_grad = True
        self.model = self.model.to(self.device)
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        if self.model_name == "custom_2d_cnn":
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=1e-4,
            )
        else:
            self.optimizer = self._create_optimizer(
                backbone_lr=1e-5,
                head_lr=learning_rate,
                weight_decay=1e-3,
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode="min", factor=0.1, patience=3)

    def forward(self, x):
        return self.model(x)

    def forward_features(self, x):
        if self.model_name == "custom_2d_cnn":
            return self.model.forward_features(x)
        elif self.model_name == "resnet":
            # torchvision ResNet forward until avgpool, before fc
            x = self.model.conv1(x)
            x = self.model.bn1(x)
            x = self.model.relu(x)
            x = self.model.maxpool(x)
    
            x = self.model.layer1(x)
            x = self.model.layer2(x)
            x = self.model.layer3(x)
            x = self.model.layer4(x)
    
            x = self.model.avgpool(x)
            x = torch.flatten(x, 1)
            return x
    
        elif self.model_name == "densenet":
            # torchvision DenseNet forward until classifier
            x = self.model.features(x)
            x = F.relu(x, inplace=True)
            x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
            x = torch.flatten(x, 1)
            return x
    
        elif self.model_name in ["efficientnet", "efficientnet2", "efficientnet3"]:
            # torchvision EfficientNet forward until classifier
            x = self.model.features(x)
            x = self.model.avgpool(x)
            x = torch.flatten(x, 1)
            return x
    
        elif self.model_name == "vit":
            # torchvision VisionTransformer feature extraction.
            # This follows torchvision's internal forward logic.
            x = self.model._process_input(x)
            n = x.shape[0]
    
            batch_class_token = self.model.class_token.expand(n, -1, -1)
            x = torch.cat([batch_class_token, x], dim=1)
    
            x = self.model.encoder(x)
    
            # CLS token
            x = x[:, 0]
            return x
    
        elif self.model_name in ["swin", "swin_s", "swin_b"]:
            # torchvision Swin forward until head
            x = self.model.features(x)
            x = self.model.norm(x)
            x = self.model.permute(x)
            x = self.model.avgpool(x)
            x = self.model.flatten(x)
            return x
    
        else:
            raise ValueError(
                f"forward_features is not implemented for model_name='{self.model_name}'"
            )

    def _make_classification_head(self, in_features, num_classes):
        return nn.Sequential(
            # nn.Linear(in_features, 512),
            # nn.BatchNorm1d(512),
            # nn.ReLU(inplace=True),
            # nn.Dropout(self.dropout),
            # nn.Linear(512, 256),
            # nn.BatchNorm1d(256),
            # nn.ReLU(inplace=True),
            # nn.Dropout(self.dropout),
            # nn.Linear(256, num_classes),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def _adapt_input_channels(self):
        """
        Adapt torchvision models from RGB input to custom input channels.
        Example:
            in_channels=12 for 4 tissue modalities × 3 slices.
        """
        if self.model_name == "custom_2d_cnn":
            return
        if self.in_channels == 3:
            return
    
        if self.model_name == "resnet":
            old_conv = self.model.conv1
            new_conv = nn.Conv2d(
                in_channels=self.in_channels,
                out_channels=old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=old_conv.bias is not None,
            )
    
            with torch.no_grad():
                old_weight = old_conv.weight.data
                mean_weight = old_weight.mean(dim=1, keepdim=True)
                new_conv.weight.copy_(mean_weight.repeat(1, self.in_channels, 1, 1))
                new_conv.weight.mul_(3.0 / float(self.in_channels))
    
                if old_conv.bias is not None:
                    new_conv.bias.copy_(old_conv.bias.data)
    
            self.model.conv1 = new_conv
    
        elif self.model_name == "densenet":
            old_conv = self.model.features.conv0
            new_conv = nn.Conv2d(
                in_channels=self.in_channels,
                out_channels=old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=old_conv.bias is not None,
            )
    
            with torch.no_grad():
                old_weight = old_conv.weight.data
                mean_weight = old_weight.mean(dim=1, keepdim=True)
                new_conv.weight.copy_(mean_weight.repeat(1, self.in_channels, 1, 1))
                new_conv.weight.mul_(3.0 / float(self.in_channels))
    
                if old_conv.bias is not None:
                    new_conv.bias.copy_(old_conv.bias.data)
    
            self.model.features.conv0 = new_conv
    
        elif self.model_name in ["efficientnet", "efficientnet2", "efficientnet3"]:
            old_conv = self.model.features[0][0]
    
            new_conv = nn.Conv2d(
                in_channels=self.in_channels,
                out_channels=old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                dilation=old_conv.dilation,
                groups=old_conv.groups,
                bias=old_conv.bias is not None,
                padding_mode=old_conv.padding_mode,
            )
    
            with torch.no_grad():
                old_weight = old_conv.weight.data
                mean_weight = old_weight.mean(dim=1, keepdim=True)
                new_conv.weight.copy_(mean_weight.repeat(1, self.in_channels, 1, 1))
                new_conv.weight.mul_(3.0 / float(self.in_channels))
    
                if old_conv.bias is not None:
                    new_conv.bias.copy_(old_conv.bias.data)
    
            self.model.features[0][0] = new_conv
    
        else:
            raise ValueError(
                f"Custom in_channels={self.in_channels} is not implemented for "
                f"model_name='{self.model_name}'."
            )
    
    def _replace_classifier_head(self):
        num_classes = len(self.classes)
        if self.model_name == "resnet":
            in_features = self.model.fc.in_features
            self.model.fc = self._make_classification_head(in_features, num_classes)
            self.head_keywords = ["fc"]
        elif self.model_name == "densenet":
            in_features = self.model.classifier.in_features
            self.model.classifier = self._make_classification_head(in_features, num_classes)
            self.head_keywords = ["classifier"]
        elif self.model_name in ["efficientnet", "efficientnet2", "efficientnet3"]:
            in_features = self.model.classifier[1].in_features
            self.model.classifier = self._make_classification_head(in_features, num_classes)
            self.head_keywords = ["classifier"]
        elif self.model_name == "vit":
            in_features = self.model.heads.head.in_features
            self.model.heads.head = self._make_classification_head(in_features, num_classes)
            self.head_keywords = ["heads.head"]
        elif self.model_name in ["swin", "swin_s", "swin_b"]:
            in_features = self.model.head.in_features
            self.model.head = self._make_classification_head(in_features, num_classes)
            self.head_keywords = ["head"]
        elif self.model_name == "custom_2d_cnn":
            self.head_keywords = ["classifier"]
        else:
            raise ValueError(f"Model {self.model_name} is not supported.")

    def _is_input_layer(self, name):
        if self.model_name == "resnet":
            return name.startswith("conv1")    
        elif self.model_name == "densenet":
            return name.startswith("features.conv0")    
        elif self.model_name in ["efficientnet", "efficientnet2", "efficientnet3"]:
            return name.startswith("features.0.0")
        return False

    def _freeze_backbone(self):
        for name, param in self.model.named_parameters():
            if any(keyword in name for keyword in self.head_keywords):
                param.requires_grad = True
    
            elif self.in_channels != 3 and self._is_input_layer(name):
                param.requires_grad = True
    
            else:
                param.requires_grad = False

    def _create_optimizer(self, backbone_lr=1e-5, head_lr=1e-3, weight_decay=1e-4):
        backbone_params, head_params = [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if any(keyword in name for keyword in self.head_keywords):
                head_params.append(param)
            else:
                backbone_params.append(param)
        param_groups = []
        if len(backbone_params) > 0:
            param_groups.append({
                "params": backbone_params,
                "lr": backbone_lr
            }) 
        if len(head_params) > 0:
            param_groups.append({
                "params": head_params,
                "lr": head_lr
            })
        optimizer = optim.AdamW(
            param_groups,
            weight_decay=weight_decay
        )
        return optimizer

    def set_trainable_parameters(
        self,
        mode="last_block",
        backbone_lr=1e-6,
        head_lr=1e-4,
        weight_decay=1e-3,
    ):
        """
        Sets trainable parameters once before a single training call.
    
        mode:
            "head"       -> train only classification head
            "last_block" -> train classification head + final feature block
            "all"        -> fine-tune the full model
        """
        if self.model_name == "custom_2d_cnn":
            for param in self.model.parameters():
                param.requires_grad = True
        
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=head_lr,
                weight_decay=weight_decay,
            )
        
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=0.1,
                patience=5,
            )
        
            return
    
        if mode not in ["head", "last_block", "all"]:
            raise ValueError("mode must be one of: 'head', 'last_block', 'all'")
    
        for name, param in self.model.named_parameters():
    
            # Full fine-tuning
            if mode == "all":
                param.requires_grad = True
                continue
    
            # Default: freeze everything
            param.requires_grad = False
    
            # Always train classification head
            if any(keyword in name for keyword in self.head_keywords):
                param.requires_grad = True

            if self.in_channels != 3 and self._is_input_layer(name):
                param.requires_grad = True
    
            # Additionally train final feature block
            if mode == "last_block":
    
                if self.model_name == "resnet" and "layer4" in name:
                    param.requires_grad = True
    
                elif self.model_name == "densenet" and "denseblock4" in name:
                    param.requires_grad = True
    
                elif self.model_name in ["efficientnet", "efficientnet2", "efficientnet3"] and "features.8" in name:
                    param.requires_grad = True
    
                elif self.model_name == "vit" and "encoder.layers.encoder_layer_11" in name:
                    param.requires_grad = True
    
                elif self.model_name in ["swin", "swin_s", "swin_b"] and "features.7" in name:
                    param.requires_grad = True
    
        self.optimizer = self._create_optimizer(
            backbone_lr=backbone_lr,
            head_lr=head_lr,
            weight_decay=weight_decay,
        )
    
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.1,
            patience=5,
        )
        
    def train_model(self, train_loader, val_loader, early_stopping, epochs=5):
        best_state_dict = None
        best_epoch = -1
        best_val_loss = float("inf")
        best_val_acc = 0.0
        best_val_bal_acc = 0.0
        best_val_macro_f1 = 0.0
        min_val_loss = None
        # Create the file name for the model weights based on data augmentation, the scenario and the name of the model
        self.weight_file_name = f"final_indices/weights/{self.scenario}/{self.model_name}.pt"
        # always new if in the case of overlapping scenarios to always use last scenario
        if self.data_augmentation == "baseline":
            self.weight_file_name = f"final_indices/weights/{self.scenario}/baseline_augmented_{self.model_name}.pt"
        elif self.data_augmentation == "strong":
            self.weight_file_name = f"final_indices/weights/{self.scenario}/strong_agumented_{self.model_name}.pt"
        if self.sub_scenario is not None:
            self.weight_file_name = self.weight_file_name.replace(f"/{self.scenario}", f"/{self.scenario}/{self.sub_scenario}")
        
        # Create the directory if it doesn't exist
        os.makedirs(os.path.dirname(self.weight_file_name), exist_ok=True)
        
        self.train_losses = []
        self.val_losses = []

        # When the weights of the model already exist, they will be loaded for the starting point of the training phase
        if min_val_loss is None and os.path.exists(self.weight_file_name):
            print("Weights already exist, start from best previous values.")
            checkpoint = torch.load(
                self.weight_file_name,
                map_location=self.device,
                weights_only=False,
            )
        
            self.model.load_state_dict(checkpoint["model_state_dict"])
        
            self.best_epoch = checkpoint["epoch"]
            self.best_val_loss = checkpoint["val_loss"]
            self.best_val_acc = checkpoint["val_acc"]
            self.best_val_bal_acc = checkpoint["val_bal_acc"]
            self.best_val_macro_f1 = checkpoint["val_macro_f1"]
        # Training loop for the different models
        for epoch in range(epochs):
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0         
            pbar_train = tqdm(train_loader, desc="Training", leave=False)
            for inputs, _, labels, _ in pbar_train:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                # Predict the input
                outputs = self.model(inputs)
                logits = outputs
                loss = self.criterion(logits, labels)
                # Execute Backpropagation
                loss.backward()
                self.optimizer.step()
                # Calculate the amount of correct predictions
                running_loss += loss.item() * inputs.size(0)
                _, predicted = logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                pbar_train.set_postfix(loss=f"{running_loss:.4f}", acc=f"{correct/total:.4f}")
            # calculate the loss of the epoch and the current accuracy
            epoch_loss = running_loss / len(train_loader.dataset)
            epoch_acc = 100 * correct / total
            self.train_losses.append(epoch_loss)

            self.model.eval()
            val_running_loss = 0.0
            val_correct = 0
            val_total = 0
            val_true, val_pred = [], []

            with torch.no_grad():
                # calculate the loss and accuracy for the predicitons on the validation set for the classification model
                pbar_val = tqdm(val_loader, desc="Val", leave=False)
                for inputs, _, labels, _ in pbar_val:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    outputs = self.model(inputs)
                    val_loss = self.criterion(outputs, labels)
                    val_running_loss += val_loss.item() * inputs.size(0)
                    _, val_predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += val_predicted.eq(labels).sum().item()
                    val_true.extend(labels.detach().cpu().numpy())
                    val_pred.extend(val_predicted.detach().cpu().numpy())
                    pbar_val.set_postfix(loss=f"{val_running_loss:.4f}", acc=f"{val_correct/val_total:.4f}")
            val_epoch_loss = val_running_loss / len(val_loader.dataset)
            val_epoch_acc = 100 * val_correct / val_total
            val_epoch_bal_acc = balanced_accuracy_score(val_true, val_pred) * 100.0
            val_epoch_macro_f1 = f1_score(
                val_true,
                val_pred,
                average="macro",
                zero_division=0,
            )                    
            self.val_losses.append(val_epoch_loss)
            # Display the epoch as well as the loss and the accuracy for the training and validation set
            print(
                f"Epoch {epoch+1}/{epochs} ----- "
                f"Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}% ----- "
                f"Validation Loss: {val_epoch_loss:.4f}, "
                f"Validation Accuracy: {val_epoch_acc:.2f}%, "
                f"Validation Balanced Acc: {val_epoch_bal_acc:.2f}%, "
                f"Validation Macro-F1: {val_epoch_macro_f1:.4f}"
            )
            if val_epoch_bal_acc > best_val_bal_acc:
                best_val_bal_acc = val_epoch_bal_acc
                best_val_loss = val_epoch_loss
                best_val_acc = val_epoch_acc
                best_val_macro_f1 = val_epoch_macro_f1
                best_epoch = epoch + 1            
                best_state_dict = copy.deepcopy(self.model.state_dict())
                checkpoint = {
                    "epoch": best_epoch,
                    "model_state_dict": best_state_dict,
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            
                    "val_loss": best_val_loss,
                    "val_acc": best_val_acc,
                    "val_bal_acc": best_val_bal_acc,
                    "val_macro_f1": best_val_macro_f1,
            
                    "model_name": self.model_name,
                    "scenario": self.scenario,
                    "data_augmentation": self.data_augmentation,
                    "sub_scenario": self.sub_scenario,
                }
            
                torch.save(checkpoint, self.weight_file_name)
                print(
                    f"  New best CNN epoch: {best_epoch} | "
                    f"val_bal_acc={best_val_bal_acc:.2f}% | "
                    f"val_acc={best_val_acc:.2f}% | "
                    f"val_loss={best_val_loss:.4f} | "
                    f"val_macro_f1={best_val_macro_f1:.4f}"
                )
            self.scheduler.step(val_epoch_loss)
            early_stopping(val_epoch_loss)
            if early_stopping.early_stop:
                print("Early stopping triggered")
                break
        if best_state_dict is not None:
            self.model.load_state_dict(best_state_dict)
        
            self.best_epoch = best_epoch
            self.best_val_loss = best_val_loss
            self.best_val_acc = best_val_acc
            self.best_val_bal_acc = best_val_bal_acc
            self.best_val_macro_f1 = best_val_macro_f1
        
            print(
                f"Loaded best CNN epoch {self.best_epoch} | "
                f"val_bal_acc={self.best_val_bal_acc:.2f}% | "
                f"val_acc={self.best_val_acc:.2f}% | "
                f"val_loss={self.best_val_loss:.4f} | "
                f"val_macro_f1={self.best_val_macro_f1:.4f}"
            )
        else:
            self.best_epoch = None
            self.best_val_loss = None
            self.best_val_acc = None
            self.best_val_bal_acc = None
            self.best_val_macro_f1 = None
        # Create a plot of the training and vlaidation loss for the training phase of the model and save it to the weights
        # loss_plot_path = self.weight_file_name.replace('.pt', '_loss_plot.png')
        # self.plot_loss(save_path=loss_plot_path)   

    def evaluate(self, test_loader):
        self.model.eval()
        running_loss = 0.0
        true_labels = []
        pred_labels = []
        with torch.no_grad():
            pbar_test = tqdm(test_loader, desc="Val", leave=False)
            for inputs, _, labels, _ in pbar_test:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                running_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                true_labels.extend(labels.cpu().numpy())
                pred_labels.extend(predicted.cpu().numpy())
                current_bal_acc = balanced_accuracy_score(true_labels, pred_labels)
                pbar_test.set_postfix(
                    loss=f"{running_loss:.4f}",
                    bal_acc=f"{current_bal_acc:.4f}",
                )
        avg_loss = running_loss / len(test_loader.dataset)
        balanced_acc = balanced_accuracy_score(true_labels, pred_labels)
        balanced_acc_percent = round(100 * balanced_acc, 2)
        cm = confusion_matrix(
            true_labels,
            pred_labels,
            labels=[0, 1, 2, 3],
        )
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=[
                "non-alzheimer",
                "very mild",
                "mild",
                "moderate",
            ],
        )
        print(f"Evaluation Balanced Accuracy on unseen data: {balanced_acc_percent}")
        plt.figure(figsize=(10, 8))
        disp.plot(cmap=plt.cm.Reds, values_format="d")
        plt.title("Confusion Matrix")
        return balanced_acc_percent
    
    def evaluate_final(self, test_loader, save_dir=None):
        # Evaluation method for the Classification model for the test set in the final ground truth performance evaluation
        # the save_dir is used to save the true positives of the coarse classifier in the simultaneous identification and classification
        self.model.eval()
        correct = 0
        total = 0
        running_loss = 0.0
        input_list = []
        true_labels = []
        pred_labels = []
        slice_path_list = []
        labels_fine_list = []
        
        with torch.no_grad():
            for inputs, labels, slice_paths, labels_fine in test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                # Forward pass
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                # Calculate the amount of correct predictions for the confusion matrix
                running_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                true_labels.extend(labels.cpu().numpy())
                pred_labels.extend(predicted.cpu().numpy())
                slice_path_list.extend(slice_paths.tolist())
                labels_fine_list.extend(labels_fine.tolist())
                input_list.extend(inputs)

        avg_loss = running_loss / len(test_loader.dataset)
        accuracy = 100 * correct / total
        cm = confusion_matrix(true_labels, pred_labels)
        if save_dir is not None:
            for i in range(len(true_labels)):
                # Save all the true positive (nodule) images together with the coarse label, the fine label and the image path of the original 2D ct slice
                # for later classification of the fine classifier
                if true_labels[i] == 0 and pred_labels[i] == 0:
                    save_path = os.path.join(save_dir, f"tensor_{i}_label_coarse_{true_labels[i]}_label_fine_{int(labels_fine_list[i][0])}.pt")
                    torch.save({
                        "image": input_list[i],
                        "label": true_labels[i],
                        "slice_paths": [int(item) for item in slice_path_list[i]],
                        "label_fine": [int(item) for item in labels_fine_list[i]]
                    }, save_path)
        # Display a Confusion Matrix for the predictions on the test set
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["non-alzheimer", "very mild", "mild", "moderate"])
        print(f"Evaluation Accuracy on unseen data: {accuracy}")
        plt.figure(figsize=(10, 8))
        disp.plot(cmap=plt.cm.Reds, values_format='d')
        plt.title("Confusion Matrix")
        plt.show()
    
    def predict(self, inputs):
        # method for the prediction of inputs for the operation mode of the classification model
        self.model.eval()
        inputs = inputs.to(self.device)
        with torch.no_grad():
            outputs = self.model(inputs)
            _, predicted = outputs.max(1)
        return predicted.cpu().numpy()
    
    def plot_loss(self, save_path=None):
        # Function to plot the training and validation loss of the model throughout the training phase
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Training Loss')
        plt.plot(self.val_losses, label='Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss Over Epochs')
        plt.legend()
        if save_path:
            plt.savefig(save_path)
        plt.show()