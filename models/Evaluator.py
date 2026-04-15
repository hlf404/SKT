from typing import Tuple
import copy
import torch
import torchmetrics
from copy import deepcopy
import pytorch_lightning as pl

from models.TabularModel import TabularModel
from models.CHARMS import ImageModelPetFinderWithRTDL
from models.ImagingModel import ImagingModel
from models.MultimodalModel import MultimodalModel
from models.DAFT import DAFT
from models.MultimodalModelMUL import MultimodalModelMUL

import numpy as np
import cvxpy as cp
import pandas as pd
import os
import csv

class Evaluator(pl.LightningModule):
    def __init__(self, hparams):
        super().__init__()
        self.save_hyperparameters(hparams)

        if self.hparams.datatype == 'imaging' or self.hparams.datatype == 'multimodal':
            self.model = ImagingModel(self.hparams)
        if self.hparams.datatype == 'charms':
            self.model = ImageModelPetFinderWithRTDL(self.hparams)
        if self.hparams.datatype == 'tabular':
            self.model = TabularModel(self.hparams)
        if self.hparams.datatype == 'imaging_and_tabular':
            self.model = MultimodalModel(self.hparams)

        task = 'binary' if self.hparams.num_classes == 2 else 'multiclass'

        self.acc_train = torchmetrics.Accuracy(task=task, num_classes=self.hparams.num_classes)
        self.acc_val = torchmetrics.Accuracy(task=task, num_classes=self.hparams.num_classes)
        self.acc_test = torchmetrics.Accuracy(task=task, num_classes=self.hparams.num_classes)

        self.auc_train = torchmetrics.AUROC(task=task, num_classes=self.hparams.num_classes)
        self.auc_val = torchmetrics.AUROC(task=task, num_classes=self.hparams.num_classes)
        self.auc_test = torchmetrics.AUROC(task=task, num_classes=self.hparams.num_classes)

        self.criterion = torch.nn.CrossEntropyLoss()

        self.best_val_score = 0

        self.automatic_optimization = False

        self.max_norm = 1.0
        self.optim_niter = 20

        self.alpha_last = np.array([1.0, 1.0], dtype=np.float32)

    def forward(self, x: torch.Tensor):
        """
    Generates a prediction from a data point
    """
        o_i, o_t = self.model(x)

        return o_i, o_t

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], _) -> None:
        """
    Runs test step
    """
        x, y = batch
        o = self.forward(x)
        o_i, o_t = o
        y_hati = self.model.head(o_i)
        if len(y_hati.shape) == 1:
            y_hati = torch.unsqueeze(y_hati, 0)

        y_hati = torch.softmax(y_hati.detach(), dim=1)

        if self.hparams.num_classes == 2:
            y_hati = y_hati[:,1]


        self.acc_test(y_hati, y)
        self.auc_test(y_hati, y)


    def test_epoch_end(self, _) -> None:
        """
    Test epoch end
    """

        test_acci = self.acc_testi.compute()
        test_auci = self.auc_testi.compute()

        self.log('test.acc', test_acci)
        self.log('test.auc', test_auci)

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], _):
        """
    Train and log.
    """
        #####--------KT----------#####
        opt = self.optimizers()
        x, y = batch

        o = self.forward(x)
        o_i, o_t = o

        y_hati = self.model.head(o_i)
        if len(y_hati.shape) == 1:
            y_hati = torch.unsqueeze(y_hati, 0)
        loss_i = self.criterion(y_hati, y)

        y_hatt = self.model.head(o_t)
        if len(y_hatt.shape) == 1:
            y_hatt = torch.unsqueeze(y_hatt, 0)
        loss_t = self.criterion(y_hatt, y)
        shared_parameters = list(self.model.head.parameters())

        self.loss_backward([loss_i, loss_t], shared_parameters)
        opt.step()
        opt.zero_grad()

        y_hati = torch.softmax(y_hati.detach(), dim=1)

        if self.hparams.num_classes == 2:
            y_hati = y_hati[:, 1]

        self.acc_train(y_hati, y)
        self.auc_train(y_hati, y)
        self.log('eval.train.loss', loss_i, on_epoch=True, on_step=False)

        return loss_i

    def training_epoch_end(self, _) -> None:
        """
    Compute training epoch metrics and check for new best values
    """
        scheduler = self.lr_schedulers()
        scheduler.step()

        self.log('eval.train.acc', self.acc_train, on_epoch=True, on_step=False, metric_attribute=self.acc_train)
        self.log('eval.train.auc', self.auc_train, on_epoch=True, on_step=False, metric_attribute=self.auc_train)

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], _) -> torch.Tensor:
        """
    Validate and log
    """
        x, y = batch

        o = self.forward(x)
        o_i, o_t = o
        y_hati = self.model.head(o_i)

        if len(y_hati.shape) == 1:
            y_hati = torch.unsqueeze(y_hati, 0)

        loss = self.criterion(y_hati, y)

        y_hati = torch.softmax(y_hati.detach(), dim=1)

        if self.hparams.num_classes == 2:
            y_hati = y_hati[:, 1]


        self.acc_val(y_hati, y)
        self.auc_val(y_hati, y)

        self.log('eval.val.loss', loss, on_epoch=True, on_step=False)

    def validation_epoch_end(self, _) -> None:
        """
    Compute validation epoch metrics and check for new best values
    """
        if self.trainer.sanity_checking:
            return

        epoch_acc_val = self.acc_val.compute()
        epoch_auc_val = self.auc_val.compute()

        self.log('eval.val.acc', epoch_acc_val, on_epoch=True, on_step=False, metric_attribute=self.acc_val)
        self.log('eval.val.auc', epoch_auc_val, on_epoch=True, on_step=False, metric_attribute=self.auc_val)

        self.best_val_score = max(self.best_val_score, epoch_acc_val)
        self.acc_val.reset()
        self.auc_val.reset()

    def configure_optimizers(self):
        """
    Sets optimizer and scheduler.
    Must use strict equal to false because if check_val_n_epochs is > 1
    because val metrics not defined when scheduler is queried
    """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.hparams.lr_eval,
                                     weight_decay=self.hparams.weight_decay)
        # optimizer = torch.optim.SGD(self.model.parameters(), lr=self.hparams.lr_eval,
        #                             weight_decay=self.hparams.weight_decay, momentum=0.6)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 10, 0.1)
        optimizer_config = {
            "optimizer": optimizer,
        }
        print("optimizer_config:\n", optimizer_config)
        if scheduler:
            optimizer_config.update({
                "lr_scheduler": {
                    "name": 'MultiStep_LR_scheduler',
                    "scheduler": scheduler,
                }})
            print("scheduler_config:\n", scheduler.state_dict())
        return optimizer_config

    def solve_p(self, G):
        alpha_1 = cp.Variable(1, nonneg=True)
        p = np.array([1.2, 1.2], dtype=np.float32)

        alpha = cp.hstack([alpha_1, self.alpha_last[1]])
        G_alpha = G @ alpha

        prvs_alpha = self.alpha_last
        G_prvs_alpha = G @ prvs_alpha
        # ?φ = 1/α + G.T @ (1 / Gα)
        phi_grad = 1.0 / prvs_alpha + G.T @ (1.0 / G_prvs_alpha)
        # φ 「 ?φ^T (α - α_prev)
        phi_alpha = phi_grad @ (alpha - prvs_alpha)
        constraints = []
        for i in range(2):
            constraints.append(
                -cp.log(alpha[i] + 1e-8) - cp.log(G_alpha[i] + 1e-8) + cp.log(p[i]) <= 0
            )

        objective = cp.Minimize(G_alpha[0]+phi_alpha)

        prob = cp.Problem(objective, constraints)

        try:
            prob.solve(solver=cp.ECOS)
            alpha_opt = alpha.value
        except Exception:
            alpha_opt = self.alpha_last

        if alpha_opt is None or not np.isfinite(alpha_opt).all():
            alpha_opt = self.alpha_last

        self.alpha_last = alpha_opt

        return torch.tensor(alpha_opt, dtype=torch.float32, device=self.device)

    def solve_balance(self, G):
        alpha = cp.Variable(2, nonneg=True)
        G_alpha = G @ alpha

        prvs_alpha = self.alpha_last
        G_prvs_alpha = G @ prvs_alpha
        # ?φ = 1/α + G.T @ (1 / Gα)
        phi_grad = 1.0 / prvs_alpha + G.T @ (1.0 / G_prvs_alpha)
        # φ 「 ?φ^T (α - α_prev)
        phi_alpha = phi_grad @ (alpha - prvs_alpha)

        constraints = []

        for i in range(2):
            constraints.append(
                -cp.log(alpha[i] + 1e-8) - cp.log(G_alpha[i] + 1e-8) <= 0
            )

        objective = cp.Minimize(cp.sum(G_alpha) + phi_alpha)

        prob = cp.Problem(objective, constraints)
        try:
            prob.solve(solver=cp.ECOS)
            alpha_opt = alpha.value
        except Exception:
            alpha_opt = self.alpha_last

        if alpha_opt is None or not np.isfinite(alpha_opt).all():
            alpha_opt = self.alpha_last

        self.alpha_last = alpha_opt

        return torch.tensor(alpha_opt, dtype=torch.float32, device=self.device)

    def solve_weights(self, GTG: np.ndarray):
        G = GTG / (np.linalg.norm(GTG) + 1e-8)
        alpha_opt = self.solve_balance(G)
        alpha_opt = self.solve_p(G)

        return alpha_opt

    def get_weighted_loss(self, losses, shared_parameters):
        grads = []
        for loss in losses:
            g = torch.autograd.grad(loss, shared_parameters, retain_graph=True, allow_unused=True)
            g = torch.cat([p.view(-1) for p in g if p is not None])
            grads.append(g)

        G = torch.stack(grads)
        GTG = torch.matmul(G, G.T).detach().cpu().numpy()

        alpha = self.solve_weights(GTG)

        g_weighted = sum(alpha[i] * grads[i] for i in range(len(grads)))
        return g_weighted, alpha

    def loss_backward(self, losses, shared_parameters):
        g_weighted, alpha = self.get_weighted_loss(losses, shared_parameters)

        for loss in losses:
            self.manual_backward(loss, retain_graph=True)
        offset = 0
        for p in shared_parameters:
            if p.grad is None:
                p.grad = torch.zeros_like(p.data)
            numel = p.numel()
            p.grad.copy_(g_weighted[offset:offset + numel].view_as(p))
            offset += numel

        if self.max_norm > 0:
            torch.nn.utils.clip_grad_norm_(shared_parameters, self.max_norm)

        return sum(loss.item() for loss in losses), alpha
