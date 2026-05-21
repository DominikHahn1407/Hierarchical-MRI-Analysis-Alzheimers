import os
import copy
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.optim as optim
from tqdm.auto import tqdm
from torchvision import transforms
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, balanced_accuracy_score, f1_score
from torchvision import models
try:
    from monai.networks.nets import DenseNet121, resnet50, EfficientNetBN
except ImportError:
    DenseNet121 = None
    resnet50 = None
    EfficientNetBN = None

class SmallAlzheimer3DCNN(nn.Module):
    def __init__(self, num_classes, dropout=0.4, in_channels=1):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv3d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),

            # Block 2
            nn.Conv3d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),

            # Block 3
            nn.Conv3d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),

            # Block 4
            nn.Conv3d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),            
        )
        self.global_pool = nn.AdaptiveAvgPool3d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward_features(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.classifier(x)
        return x

class TransferLearningModel(nn.Module):
    def __init__(self, classes, model_name, device='cuda' if torch.cuda.is_available() else 'cpu', learning_rate=1e-4, data_augmentation=False, scenario=None, sub_scenario=None, final_evaluation=False, dropout=0.4, class_weights=None, in_channels=1):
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
        self.head_keywords = []
        self.in_channels = in_channels
        if self.model_name == "monai_densenet121_3d":
            if DenseNet121 is None:
                raise ImportError("Please install MONAI: pip install monai")
            self.model = DenseNet121(
                spatial_dims=3,
                in_channels=self.in_channels,
                out_channels=len(self.classes),
            )
            self.head_keywords = ["class_layers"]
        elif self.model_name == "monai_resnet50_3d":
            if resnet50 is None:
                raise ImportError("Please install MONAI: pip install monai")
            self.model = resnet50(
                spatial_dims=3,
                n_input_channels=self.in_channels,
                num_classes=len(self.classes),
            )
            self.head_keywords = ["fc"]
        elif self.model_name == "monai_efficientnet_b0_3d":
            if EfficientNetBN is None:
                raise ImportError("Please install MONAI: pip install monai")
            self.model = EfficientNetBN(
                model_name="efficientnet-b0",
                spatial_dims=3,
                in_channels=self.in_channels,
                num_classes=len(self.classes),
                pretrained=False,
            )        
            self.head_keywords = ["_fc"]     
        elif self.model_name == "custom_3d_cnn":
            self.model = SmallAlzheimer3DCNN(
                num_classes=len(self.classes),
                dropout=self.dropout,
                in_channels=self.in_channels,
            )
            self.head_keywords = ["classifier"]
        else:
            raise ValueError(f"Model '{self.model_name}' is not supported.")
        if self.model_name == "custom_3d_cnn":
            for param in self.model.parameters():
                param.requires_grad = True
        else:
            self._freeze_backbone()
        self.model = self.model.to(self.device)
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        self.optimizer = self._create_optimizer(backbone_lr=1e-5, head_lr=learning_rate, weight_decay=1e-3)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode="min", factor=0.1, patience=3)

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
            nn.Dropout(self.dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.model(x)

    def forward_features(self, x):
        if self.model_name == "custom_3d_cnn":
                return self.model.forward_features(x)
        
        elif self.model_name == "monai_densenet121_3d":
            x = self.model.features(x)
            x = F.relu(x, inplace=True)
            x = F.adaptive_avg_pool3d(x, output_size=1)
            x = torch.flatten(x, 1)
            return x
    
        elif self.model_name == "monai_resnet50_3d":
            x = self.model.conv1(x)
            x = self.model.bn1(x)
            x = self.model.act(x)
            x = self.model.maxpool(x)
    
            x = self.model.layer1(x)
            x = self.model.layer2(x)
            x = self.model.layer3(x)
            x = self.model.layer4(x)
    
            x = self.model.avgpool(x)
            x = torch.flatten(x, 1)
            return x
    
        elif self.model_name == "monai_efficientnet_b0_3d":
            x = self.model._conv_stem_padding(x)
            x = self.model._conv_stem(x)
            x = self.model._bn0(x)
            x = self.model._swish(x)
    
            x = self.model._blocks(x)
    
            x = self.model._conv_head_padding(x)
            x = self.model._conv_head(x)
            x = self.model._bn1(x)
            x = self.model._swish(x)
    
            x = self.model._avg_pooling(x)
            x = torch.flatten(x, 1)
            return x
    
        else:
            raise ValueError(
                f"forward_features is not implemented for model_name='{self.model_name}'"
            )       
    
    def _freeze_backbone(self):
        for name, param in self.model.named_parameters():
            if any(keyword in name for keyword in self.head_keywords):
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
    
        if mode not in ["head", "last_block", "all"]:
            raise ValueError("mode must be one of: 'head', 'last_block', 'all'")

        if self.model_name == "custom_3d_cnn":
            for param in self.model.parameters():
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
                return    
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
    
            # Additionally train final feature block
            if mode == "last_block": 
                if self.model_name == "monai_densenet121_3d" and "features.denseblock4" in name:
                    param.requires_grad = True
    
                elif self.model_name in ["monai_resnet18_3d", "monai_resnet50_3d"] and "layer4" in name:
                    param.requires_grad = True
    
                elif self.model_name in ["medicalnet_resnet18", "medicalnet_resnet50"] and "layer4" in name:
                    param.requires_grad = True

                elif self.model_name == "monai_efficientnet_b0_3d" and ("_blocks.6" in name or "_conv_head" in name or "_bn1" in name):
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
        use_amp = str(self.device).startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        for epoch in range(epochs):
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0         
            pbar_train = tqdm(train_loader, desc="Training", leave=False)
            for inputs, _, labels, _ in pbar_train:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                # Predict the input
                with torch.amp.autocast("cuda", enabled=use_amp):    
                    outputs = self.model(inputs)
                    logits = outputs
                    loss = self.criterion(logits, labels)
                # Execute Backpropagation
                scaler.scale(loss).backward()
                scaler.step(self.optimizer)
                scaler.update()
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
            for inputs, _, labels, slice_paths, labels_fine in test_loader:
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
        cm = confusion_matrix(true_labels, pred_labels, labels=list(range(len(self.classes))),)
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
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=self.classes)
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