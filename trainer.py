import os
import pdb
import numpy as np
import pickle
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# torch.autograd.set_detect_anomaly(True)

from utils.common_utils import AverageMeter, accuracy


class Trainer():
    def __init__(self, args, model, logger, criterion, criterion_person, optimizer,
                 train_loader=None, test_loader=None):

        self.args = args
        self.logger = logger
        self.optimizer = optimizer
        self.criterion = criterion
        self.criterion_person = criterion_person
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader

    def KLcriterion(self,p,q):
        loss = F.kl_div(torch.log_softmax(q, dim=1), torch.softmax(p, dim=1), reduction='mean')
        return loss
    def train(self, epoch):

        batch_time = AverageMeter()
        data_time = AverageMeter()
        loss = AverageMeter()
        top1 = AverageMeter()
        top3 = AverageMeter()
        topi = AverageMeter()
        topc = AverageMeter()
        topgi = AverageMeter()
        topT = AverageMeter()
        constras_loss = AverageMeter()


        batch_start_time = time.time()

        self.model.train()
        self.criterion.train()
        self.criterion_person.train()

        for i, batch_data in enumerate(self.train_loader):
            (joint_feats, targets_thisbatch,
             video_thisbatch, clip_thisbatch,
             person_labels, ball_feats) = batch_data

            data_time.update(time.time() - batch_start_time)

            self.optimizer.zero_grad()

            # normalize the prototypes safely
            with torch.no_grad():
                prototypes_module = self.model.module.prototypes if hasattr(self.model, 'module') else self.model.prototypes
                w = prototypes_module.weight.data.clone()
                w = nn.functional.normalize(w, dim=1, p=2, eps=1e-8)
                prototypes_module.weight.copy_(w)
            joint_feats = joint_feats.cuda()
            ball_feats = ball_feats.cuda()
            # model forward pass
            pred_logits_thisbatch, pred_logits_person, scores,  Pdata = self.model(
                joint_feats, ball_feats)

            scores_c = scores[0]
            scores_i = scores[1]
            scores_g = scores[2]
            scores_m = scores[3]

            with torch.no_grad():
                q_c = self.sinkhorn(scores_c, nmb_iters=self.args.sinkhorn_iterations)
                q_i = self.sinkhorn(scores_i, nmb_iters=self.args.sinkhorn_iterations)
                q_g = self.sinkhorn(scores_g, nmb_iters=self.args.sinkhorn_iterations)
                q_m = self.sinkhorn(scores_m, nmb_iters=self.args.sinkhorn_iterations)


            p_m = scores_m / self.args.temperature
            p_c = scores_c / self.args.temperature
            p_i = scores_i / self.args.temperature
            p_g = scores_g / self.args.temperature

            contrastive_clustering_loss = self.args.loss_coe_constrastive_clustering * (
                    self.swap_prediction(p_c, p_i, q_c, q_i) +
                    self.swap_prediction(p_m, p_c, q_m, q_c) +
                    self.swap_prediction(p_m, p_i, q_m, q_i) +
                    self.swap_prediction(p_m, p_g, q_m, q_g) +
                    self.swap_prediction(p_i, p_g, q_i, q_g) +
                    self.swap_prediction(p_c, p_g, q_c, q_g)
            ) / 6.0  # 6 pairs of views

            # measure accuracy and record loss 
            targets_thisbatch = targets_thisbatch.to(pred_logits_thisbatch[0][0].device)
            person_labels = person_labels.flatten(0, 1).to(pred_logits_thisbatch[0][0].device)
            loss_thisbatch, prec1, prec3,  prec1i, prec1gi, prec1c, preTotal1 = self.loss_acc_compute(
                pred_logits_thisbatch, targets_thisbatch, pred_logits_person, person_labels)

            loss_thisbatch += contrastive_clustering_loss

            # NaN guard: check finite before updating meters or backpropping
            if not torch.isfinite(loss_thisbatch):
                self.logger.warning(
                    f'[Epoch {epoch}][Batch {i+1}] Loss is {loss_thisbatch.item()} — skipping batch.')
                self.optimizer.zero_grad()
                continue

            # Update running meters only for valid batches to preserve epoch averages
            constras_loss.update(contrastive_clustering_loss.data.item(), len(targets_thisbatch))
            loss.update(loss_thisbatch.data.item(), len(targets_thisbatch))
            top1.update(prec1.item(), len(targets_thisbatch))
            topi.update(prec1i.item(), len(targets_thisbatch))
            topc.update(prec1c.item(), len(targets_thisbatch))
            topgi.update(prec1gi.item(), len(targets_thisbatch))
            topT.update(preTotal1.item(), len(targets_thisbatch))
            top3.update(prec3.item(), len(targets_thisbatch))

            loss_thisbatch.backward()

            # Gradient sanity check: skip optimizer step if gradients exploded to NaN/Inf
            valid_gradients = True
            for param in self.model.parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    valid_gradients = False
                    break

            if not valid_gradients:
                self.logger.warning(
                    f'[Epoch {epoch}][Batch {i+1}] Gradients contain NaN/Inf — skipping optimizer step.')
                self.optimizer.zero_grad()
                continue

            # Gradient clipping — essential for SSM / Mamba recurrent parameters
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # finish
            batch_time.update(time.time() - batch_start_time)
            batch_start_time = time.time()

            self.logger.info('Train [e{0:02d}][{1}/{2}] '
                             'Time {batch_time.val:.3f}({batch_time.avg:.3f}) '
                             'Data {data_time.val:.3f}({data_time.avg:.3f}) '
                             'Loss {loss.val:.4f}({loss.avg:.4f}) '
                             'Loss Constrastive {constras_loss.val:.4f}({constras_loss.avg:.4f}) '
                             'Top1 {top1.val:.4f}({top1.avg:.4f}) '
                             'Top3 {top3.val:.4f}({top3.avg:.4f}) '
                             'Topi {topi.val:.4f}({topi.avg:.4f}) '
                             'Topc {topc.val:.4f}({topc.avg:.4f}) '
                             'Topgi {topgi.val:.4f}({topgi.avg:.4f}) '
                             'TopT {topT.val:.4f}({topT.avg:.4f}) '.format(
                epoch, i + 1, len(self.train_loader), batch_time=batch_time,
                data_time=data_time,
                loss=loss, constras_loss=constras_loss, top1=top1, top3=top3,
                topi=topi, topgi=topgi, topc=topc, topT=topT))


    @torch.no_grad()
    def test(self, epoch):
        batch_time = AverageMeter()
        data_time = AverageMeter()
        loss = AverageMeter()
        top1 = AverageMeter()
        top3 = AverageMeter()
        topi = AverageMeter()
        topc = AverageMeter()
        topgi = AverageMeter()
        topT = AverageMeter()

        batch_start_time = time.time()

        self.model.eval()
        self.criterion.eval()
        self.criterion_person.eval()

        all_preds = []
        all_targets = []

        for i, batch_data in enumerate(self.test_loader):
            (joint_feats, targets_thisbatch,
             video_thisbatch, clip_thisbatch,
             person_labels, ball_feats) = batch_data

            data_time.update(time.time() - batch_start_time)

            # normalize the prototypes safely
            with torch.no_grad():
                prototypes_module = self.model.module.prototypes if hasattr(self.model, 'module') else self.model.prototypes
                w = prototypes_module.weight.data.clone()
                w = nn.functional.normalize(w, dim=1, p=2, eps=1e-8)
                prototypes_module.weight.copy_(w)

            joint_feats = joint_feats.cuda()
            ball_feats = ball_feats.cuda()
            # model forward
            pred_logits_thisbatch, pred_logits_person, _,  Pdata = self.model(joint_feats,
                                                                                          ball_feats)

            # measure accuracy and record loss 
            targets_thisbatch = targets_thisbatch.to(pred_logits_thisbatch[0][0].device)
            person_labels = person_labels.flatten(0, 1).to(pred_logits_thisbatch[0][0].device)

            loss_thisbatch, prec1, prec3,  prec1i, prec1gi, prec1c, preTotal1 = self.loss_acc_compute(
                pred_logits_thisbatch, targets_thisbatch, pred_logits_person, person_labels)



            loss.update(loss_thisbatch.data.item(), len(targets_thisbatch))

            top1.update(prec1.item(), len(targets_thisbatch))
            top3.update(prec3.item(), len(targets_thisbatch))
            topi.update(prec1i.item(), len(targets_thisbatch))
            topc.update(prec1c.item(), len(targets_thisbatch))
            topgi.update(prec1gi.item(), len(targets_thisbatch))
            topT.update(preTotal1.item(), len(targets_thisbatch))

            # Collect predictions (last layer, Primary Group head index 2) for Precision/Recall/F1
            preds_batch = pred_logits_thisbatch[-1][2].argmax(dim=-1).detach().cpu().numpy()
            all_preds.extend(preds_batch.tolist())
            all_targets.extend(targets_thisbatch.detach().cpu().numpy().tolist())

            # finish
            batch_time.update(time.time() - batch_start_time)
            batch_start_time = time.time()

            self.logger.info('Test [e{0:02d}][{1}/{2}] '
                             'Time {batch_time.val:.3f}({batch_time.avg:.3f}) '
                             'Data {data_time.val:.3f}({data_time.avg:.3f}) '
                             'Loss {loss.val:.4f}({loss.avg:.4f}) '
                             'Top1 {top1.val:.4f}({top1.avg:.4f}) '
                             'Top3 {top3.val:.4f}({top3.avg:.4f}) '
                             'Topi {topi.val:.4f}({topi.avg:.4f}) '
                             'Topc {topc.val:.4f}({topc.avg:.4f}) '
                             'Topgi {topgi.val:.4f}({topgi.avg:.4f}) '
                             'TopT {topT.val:.4f}({topT.avg:.4f}) '
                             .format(
                epoch, i + 1, len(self.test_loader), batch_time=batch_time,
                data_time=data_time,
                loss=loss, top1=top1, top3=top3,
                topi=topi, topgi=topgi, topc=topc, topT=topT))

        try:
            from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, classification_report
            import numpy as np
            prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
                all_targets, all_preds, average='macro', zero_division=0)
            prec_wt, rec_wt, f1_wt, _ = precision_recall_fscore_support(
                all_targets, all_preds, average='weighted', zero_division=0)
            cm = confusion_matrix(all_targets, all_preds)
            per_class_acc = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
            mpca = float(np.mean(per_class_acc)) * 100.0
            self.logger.info(
                f"=== Metrics @epoch-{epoch} === MPCA: {mpca:.3f}% | "
                f"Macro P/R/F1: {prec_macro*100:.3f}% / {rec_macro*100:.3f}% / {f1_macro*100:.3f}% | "
                f"Weighted P/R/F1: {prec_wt*100:.3f}% / {rec_wt*100:.3f}% / {f1_wt*100:.3f}%"
            )
            self.logger.info("Classification Report:\n" + classification_report(
                all_targets, all_preds, digits=4, zero_division=0))
            self.logger.info("Confusion Matrix:\n" + str(cm))
        except Exception as e:
            self.logger.warning(f"Detailed metrics skipped: {e}")

        return top1.avg, top3.avg, loss.avg, topi.avg, topc.avg, topgi.avg,topT.avg

    def loss_acc_compute(
            self, pred_logits_thisbatch, targets_thisbatch,
            pred_logits_person=None, person_labels=None):

        loss_thisbatch = 0

        # Sanitize person labels to map any out-of-range labels to -1 (ignored by criterion_person)
        if person_labels is not None:
            valid_person_labels = person_labels.clone()
            invalid_mask = (valid_person_labels < 0) | (valid_person_labels >= self.args.num_person_action_classes)
            valid_person_labels[invalid_mask] = -1
            has_valid_person = (valid_person_labels != -1).sum() > 0
        else:
            valid_person_labels = None
            has_valid_person = False

        for l in range(self.args.trans_layers):
            person_loss = self.criterion_person(pred_logits_person[l], valid_person_labels) if has_valid_person else 0.0

            if l == self.args.trans_layers - 1:  # if last layer
                loss_thisbatch += self.args.loss_coe_last_TNT * (
                        self.args.loss_coe_relation * self.criterion(pred_logits_thisbatch[l][0], targets_thisbatch) +
                        self.args.loss_coe_inter * self.criterion(pred_logits_thisbatch[l][1], targets_thisbatch) +
                        self.args.loss_coe_group * self.criterion(pred_logits_thisbatch[l][2], targets_thisbatch) +
                        self.args.loss_coe_group * self.criterion(pred_logits_thisbatch[l][3], targets_thisbatch) +
                        self.args.loss_coe_person * person_loss )

                if getattr(self.args, 'model_type', '') == 'bi-causal-unified':
                    from models.unified_modules import compute_symmetric_kl_loss
                    loss_thisbatch += 0.5 * compute_symmetric_kl_loss(
                        pred_logits_thisbatch[l][0], pred_logits_thisbatch[l][1]
                    )

                prec1, prec3 = accuracy(pred_logits_thisbatch[l][2], targets_thisbatch, topk=(1, 3))
                prec1i, prec3i = accuracy(pred_logits_thisbatch[l][1], targets_thisbatch, topk=(1, 3))
                prec1c, prec3c = accuracy(pred_logits_thisbatch[l][0], targets_thisbatch, topk=(1, 3))
                prec1gi, prec3gi = accuracy(pred_logits_thisbatch[l][3], targets_thisbatch, topk=(1, 3))
                total = pred_logits_thisbatch[l][0] + pred_logits_thisbatch[l][1] + pred_logits_thisbatch[l][-1]
                preTotal1, preTotal3 = accuracy(total, targets_thisbatch, topk=(1, 3))

            else:  # not last layer
                loss_thisbatch += (
                        self.args.loss_coe_relation * self.criterion(pred_logits_thisbatch[l][0], targets_thisbatch) +
                        self.args.loss_coe_inter * self.criterion(pred_logits_thisbatch[l][1], targets_thisbatch) +
                        self.args.loss_coe_group * self.criterion(pred_logits_thisbatch[l][2], targets_thisbatch) +
                        self.args.loss_coe_group * self.criterion(pred_logits_thisbatch[l][3], targets_thisbatch) +
                        self.args.loss_coe_person * person_loss )

        return loss_thisbatch, prec1, prec3, prec1i, prec1gi, prec1c, preTotal1


    def sinkhorn(self, scores, epsilon=0.05, nmb_iters=3):
        """Numerically-stable Sinkhorn-Knopp transport."""
        eps = 1e-8
        with torch.no_grad():
            scores_clean = torch.nan_to_num(scores, nan=0.0)
            scores_stable = scores_clean - scores_clean.max(dim=1, keepdim=True)[0]
            Q = torch.exp(torch.clamp(scores_stable / epsilon, min=-50.0, max=50.0)).t()   # (K, B)
            K, B = Q.shape

            sum_Q = torch.sum(Q).clamp(min=eps)
            Q /= sum_Q

            device = scores.device
            r = torch.ones(K, device=device) / K
            c = torch.ones(B, device=device) / B

            for _ in range(nmb_iters):
                u = torch.sum(Q, dim=1).clamp(min=eps)    # (K,)
                Q *= (r / u).unsqueeze(1)
                v = torch.sum(Q, dim=0).clamp(min=eps)    # (B,)
                Q *= (c / v).unsqueeze(0)

            col_sum = torch.sum(Q, dim=0, keepdim=True).clamp(min=eps)
            res = (Q / col_sum).t().float()
            return torch.nan_to_num(res, nan=1.0 / K)

    def swap_prediction(self, p_t, p_s, q_t, q_s):
        p_s = torch.clamp(p_s, min=-50.0, max=50.0)
        p_t = torch.clamp(p_t, min=-50.0, max=50.0)
        loss = - 0.5 * (
                torch.mean(
                    torch.sum(
                        q_t * F.log_softmax(p_s, dim=1), dim=1)
                ) + torch.mean(torch.sum(q_s * F.log_softmax(p_t, dim=1), dim=1)))
        return loss
