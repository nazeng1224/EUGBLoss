import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class EUGBloss(nn.Module):
    """Evidential Uncertainty-Guided Boundary loss for binary segmentation.

    Class 0 represents background; class 1 represents the foreground region.

    Args:
        seg_class (int): Number of classes.
        init_lambda (float): Initial regularization coefficient at epoch 0.
        end_lambda (float): Final regularization coefficient reached at T_max.
        gamma (float): Exponent of the belief weight (1 - belief) ** gamma.
        T_max (int): Cosine annealing duration in epochs.
    """
    def __init__(self, seg_class=2, init_lambda=0.1, end_lambda=1, gamma=10, T_max=10):
        super(EUGBloss, self).__init__()
        self.classes = seg_class
        self.init_lambda = init_lambda
        self.end_lambda = end_lambda
        self.lambda_reg = init_lambda
        self.T_max = T_max
        self.gamma = gamma

    def update_lambda(self, epoch):
        if epoch > self.T_max:
            self.lambda_reg = self.end_lambda
        else:
            self.lambda_reg = self.init_lambda + (1 / 2) * (self.end_lambda - self.init_lambda) * (
                    1 + math.cos((epoch / self.T_max + 1) * math.pi)
            )
        return self.lambda_reg

    def kl_divergence(self, alpha, target, pred):
        lbl = torch.cat([1 - target, target], dim=1)

        alpha_tilde = lbl + (1 - lbl) * alpha

        strength_tilde = torch.sum(alpha_tilde, dim=1, keepdim=True)

        first = (
                torch.lgamma(strength_tilde)
                - torch.lgamma(alpha_tilde.new_tensor(float(self.classes)))
                - (torch.lgamma(alpha_tilde)).sum(dim=1, keepdim=True)
        )

        second = (
                (alpha_tilde - 1) *
                (torch.digamma(alpha_tilde) - torch.digamma(strength_tilde))
        ).sum(dim=1, keepdim=True)

        FP = torch.logical_and(pred, 1 - target)
        FN = torch.logical_and(1 - pred, target)

        false_seg = FP + FN
        false_seg = false_seg.float()

        kl = false_seg * (first + second)
        kl = kl.view(kl.size(0), -1)
        false_seg = false_seg.view(false_seg.size(0), -1)
        false_num = torch.count_nonzero(false_seg, dim=1)
        device = false_num.device
        false_num = torch.where(false_num == 0, torch.tensor(1).to(device), false_num)
        kl = kl.sum(1)
        kl = kl / false_num

        kl = kl.sum() / kl.size(0)

        return kl

    def entropy(self, evidence, S, pred, target):
        device = target.device
        belief = evidence / (S.expand(evidence.shape))

        weights = (1 - belief) ** self.gamma

        lbl = torch.cat([1 - target, target], dim=1)

        entropy = -lbl * weights * torch.log(belief.clamp_min(1e-8))

        TP = torch.logical_and(pred, target)
        TP = TP.float()
        TN = torch.logical_and(1 - pred, 1 - target)
        TN = TN.float()

        true_seg = TP + TN

        entropy = true_seg * entropy

        entropy = entropy.view(entropy.size(0), -1)
        true_seg = true_seg.view(true_seg.size(0), -1)
        true_num = torch.count_nonzero(true_seg, dim=1)
        true_num = torch.where(true_num == 0, torch.tensor(1).to(device), true_num)
        entropy = entropy.sum(1)
        entropy = entropy / true_num

        entropy = entropy.sum() / entropy.size(0)

        return entropy

    def forward(self, input, target, epoch):
        """Compute the total EUGB loss and its two regularization components.

        Args:
            input (torch.Tensor): Raw floating-point logits of shape
                [B, 2, H, W]. Channels 0 and 1 correspond to background and
                foreground, respectively.
            target (torch.Tensor): Binary labels of shape [B, 1, H, W], with
                0 for background and 1 for foreground. Use a numeric tensor
                (float32 recommended), not a bool tensor or two-channel
                one-hot encoding. Batch size, spatial dimensions, and device
                must match input.
            epoch (int): Nonnegative current training epoch, starting at 0.
                Controls the cosine schedule of the regularization coefficient.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Three scalar tensors:
                loss: Total loss = L_UCE + self.lambda_reg * (kl + entropy).
                    L_UCE is averaged over pixels and then over the batch.
                    Use this total loss for backpropagation.
                kl: KL regularization on mis-segmented pixels.
                    Averaged over incorrect pixels in each image, then over
                    the batch.
                entropy: Belief regularization on correctly segmented pixels,
                    corresponding to L_Entropy in the paper. Averaged over
                    correct pixels in each image, then over the batch.
        """

        evidence = F.softplus(input)
        alpha = evidence + 1
        S = torch.sum(alpha, dim=1, keepdim=True)
        uncertainty = self.classes / S

        cross_entropy = F.cross_entropy(input, target.squeeze(1).long(), reduction="none")

        uce_loss = (uncertainty.squeeze(1) * cross_entropy).mean()

        pred_hard = torch.argmax(evidence, dim=1, keepdim=True)

        kl = self.kl_divergence(alpha, target, pred_hard)
        entropy = self.entropy(evidence, S, pred_hard, target)

        self.lambda_reg = self.update_lambda(epoch)
        eugb_loss = uce_loss + self.lambda_reg * (kl + entropy)

        return eugb_loss, kl, entropy