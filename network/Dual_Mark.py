from .DW_EncoderDecoder import *
from .Patch_Discriminator import Patch_Discriminator
import torch
import kornia.losses
import lpips


class Network:

    def __init__(self, message_length, noise_layers_R, noise_layers_F,
                 device, batch_size, lr, beta1,
                 attention_encoder, attention_decoder,
                 weight, mask_weight=5.0):
        # ── device ────────────────────────────────────────────────────────────
        self.device = device

        # ── loss functions ────────────────────────────────────────────────────
        self.criterion_MSE   = nn.MSELoss().to(device)
        self.criterion_LPIPS = lpips.LPIPS().to(device)
        # BCE for spatial mask (new)
        self.criterion_BCE   = nn.BCELoss().to(device)

        # ── loss weights (original 5) ─────────────────────────────────────────
        self.encoder_weight       = weight[0]
        self.decoder_weight_C     = weight[1]
        self.decoder_weight_R     = weight[2]
        self.decoder_weight_F     = weight[3]
        self.discriminator_weight = weight[4]

        # ── loss weight for spatial localization (new) ────────────────────────
        self.mask_weight = mask_weight

        # ── networks ──────────────────────────────────────────────────────────
        self.encoder_decoder = DW_EncoderDecoder(
            message_length, noise_layers_R, noise_layers_F,
            attention_encoder, attention_decoder
        ).to(device)
        self.discriminator = Patch_Discriminator().to(device)

        self.encoder_decoder = torch.nn.DataParallel(self.encoder_decoder)
        self.discriminator   = torch.nn.DataParallel(self.discriminator)

        # mark "cover" as 1, "encoded" as -1  (RaGAN labels, unchanged)
        self.label_cover   =  1.0
        self.label_encoded = -1.0

        # noise layers have no learnable parameters
        for p in self.encoder_decoder.module.noise.parameters():
            p.requires_grad = False

        # ── optimizers ────────────────────────────────────────────────────────
        self.opt_encoder_decoder = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.encoder_decoder.parameters()),
            lr=lr, betas=(beta1, 0.999)
        )
        self.opt_discriminator = torch.optim.Adam(
            self.discriminator.parameters(), lr=lr, betas=(beta1, 0.999)
        )

    # ──────────────────────────────────────────────────────────────────────────
    # helpers
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _compute_swap_mask(noised_image_F, encoded_images, threshold=0.05):
        """
        Derive a binary ground-truth swap mask from pixel-level differences.
        Pixels where the face-swap changed the encoded image by more than
        `threshold` (in [-1,1] space) are labelled as manipulated (=1).

        Returns shape (B, 1, H, W), dtype float, values in {0, 1}.
        """
        with torch.no_grad():
            diff = (noised_image_F.detach() - encoded_images.detach()).abs()
            # average across RGB channels → (B, 1, H, W)
            diff_mean = diff.mean(dim=1, keepdim=True)
            swap_mask_gt = (diff_mean > threshold).float()
        return swap_mask_gt

    @staticmethod
    def _compute_iou(pred_map, gt_mask):
        """
        Intersection-over-Union between binarised prediction and ground truth.
        pred_map : (B, 1, H, W) float in [0,1]
        gt_mask  : (B, 1, H, W) float in {0,1}
        """
        with torch.no_grad():
            pred_bin     = (pred_map.detach() > 0.5).float()
            intersection = (pred_bin * gt_mask).sum()
            union        = (pred_bin + gt_mask).clamp(0, 1).sum()
            iou          = (intersection / (union + 1e-8)).item()
        return iou

    def decoded_message_error_rate(self, message, decoded_message):
        length = message.shape[0]
        message         = message.gt(0)
        decoded_message = decoded_message.gt(0)
        error_rate = float(sum(message != decoded_message)) / length
        return error_rate

    def decoded_message_error_rate_batch(self, messages, decoded_messages):
        error_rate = 0.0
        batch_size = len(messages)
        for i in range(batch_size):
            error_rate += self.decoded_message_error_rate(messages[i], decoded_messages[i])
        error_rate /= batch_size
        return error_rate

    # ──────────────────────────────────────────────────────────────────────────
    # train
    # ──────────────────────────────────────────────────────────────────────────

    def train(self, images: torch.Tensor, messages: torch.Tensor, masks: torch.Tensor):
        self.encoder_decoder.train()
        self.discriminator.train()

        with torch.enable_grad():
            images, messages, masks = (images.to(self.device),
                                       messages.to(self.device),
                                       masks.to(self.device))

            # ── forward ───────────────────────────────────────────────────────
            (encoded_images,
             noised_images_C,
             noised_images_F,
             decoded_messages_C,
             decoded_messages_R,
             decoded_messages_F,
             decoded_masks_F) = self.encoder_decoder(images, messages, masks)

            # ground-truth swap mask (derived from pixel differences, no labels needed)
            swap_mask_gt = self._compute_swap_mask(noised_images_F, encoded_images)

            # ── train discriminator (RaGAN, unchanged) ────────────────────────
            for p in self.discriminator.parameters():
                p.requires_grad = True

            self.opt_discriminator.zero_grad()

            d_label_cover   = self.discriminator(images)
            d_label_encoded = self.discriminator(encoded_images.detach())

            d_loss = (
                self.criterion_MSE(
                    d_label_cover - torch.mean(d_label_encoded),
                    self.label_cover * torch.ones_like(d_label_cover)
                ) +
                self.criterion_MSE(
                    d_label_encoded - torch.mean(d_label_cover),
                    self.label_encoded * torch.ones_like(d_label_encoded)
                )
            )
            d_loss.backward()
            self.opt_discriminator.step()

            # ── train encoder + decoders ──────────────────────────────────────
            for p in self.discriminator.parameters():
                p.requires_grad = False

            self.opt_encoder_decoder.zero_grad()

            # adversarial loss (RaGAN, unchanged)
            g_label_cover   = self.discriminator(images)
            g_label_encoded = self.discriminator(encoded_images)
            g_loss_on_discriminator = (
                self.criterion_MSE(
                    g_label_cover - torch.mean(g_label_encoded),
                    self.label_encoded * torch.ones_like(g_label_cover)
                ) +
                self.criterion_MSE(
                    g_label_encoded - torch.mean(g_label_cover),
                    self.label_cover * torch.ones_like(g_label_encoded)
                )
            )

            # encoder quality losses (unchanged)
            g_loss_on_encoder_MSE   = self.criterion_MSE(encoded_images, images)
            g_loss_on_encoder_LPIPS = torch.mean(self.criterion_LPIPS(encoded_images, images))

            # bit-level decoder losses (unchanged)
            g_loss_on_decoder_C = self.criterion_MSE(decoded_messages_C, messages)
            g_loss_on_decoder_R = self.criterion_MSE(decoded_messages_R, messages)
            g_loss_on_decoder_F = self.criterion_MSE(decoded_messages_F, torch.zeros_like(messages))

            # ── spatial localization loss (new) ───────────────────────────────
            g_loss_on_decoder_F_spatial = self.criterion_BCE(decoded_masks_F, swap_mask_gt)

            # ── total loss ────────────────────────────────────────────────────
            g_loss = (
                self.discriminator_weight * g_loss_on_discriminator
                + self.encoder_weight     * g_loss_on_encoder_MSE
                + self.decoder_weight_C   * g_loss_on_decoder_C
                + self.decoder_weight_R   * g_loss_on_decoder_R
                + self.decoder_weight_F   * g_loss_on_decoder_F
                + self.mask_weight        * g_loss_on_decoder_F_spatial   # new term
            )

            g_loss.backward()
            self.opt_encoder_decoder.step()

            # image quality metrics (unchanged)
            psnr = -kornia.losses.psnr_loss(encoded_images.detach(), images, 2)
            ssim = 1 - 2 * kornia.losses.ssim_loss(
                encoded_images.detach(), images, window_size=11, reduction="mean"
            )

        # ── bit error rates (unchanged) ───────────────────────────────────────
        error_rate_C = self.decoded_message_error_rate_batch(messages, decoded_messages_C)
        error_rate_R = self.decoded_message_error_rate_batch(messages, decoded_messages_R)
        error_rate_F = self.decoded_message_error_rate_batch(messages, decoded_messages_F)

        # ── spatial IoU (new) ─────────────────────────────────────────────────
        iou_F = self._compute_iou(decoded_masks_F, swap_mask_gt)

        result = {
            "g_loss":                        g_loss,
            "error_rate_C":                  error_rate_C,
            "error_rate_R":                  error_rate_R,
            "error_rate_F":                  error_rate_F,
            "psnr":                          psnr,
            "ssim":                          ssim,
            "g_loss_on_discriminator":       g_loss_on_discriminator,
            "g_loss_on_encoder_MSE":         g_loss_on_encoder_MSE,
            "g_loss_on_encoder_LPIPS":       g_loss_on_encoder_LPIPS,
            "g_loss_on_decoder_C":           g_loss_on_decoder_C,
            "g_loss_on_decoder_R":           g_loss_on_decoder_R,
            "g_loss_on_decoder_F":           g_loss_on_decoder_F,
            "g_loss_on_decoder_F_spatial":   g_loss_on_decoder_F_spatial,   # new
            "iou_F":                         iou_F,                          # new
            "d_loss":                        d_loss,
        }
        return result

    # ──────────────────────────────────────────────────────────────────────────
    # validation
    # ──────────────────────────────────────────────────────────────────────────

    def validation(self, images: torch.Tensor, messages: torch.Tensor, masks: torch.Tensor):
        self.encoder_decoder.eval()
        self.encoder_decoder.module.noise.train()
        self.discriminator.eval()

        with torch.no_grad():
            images, messages, masks = (images.to(self.device),
                                       messages.to(self.device),
                                       masks.to(self.device))

            (encoded_images,
             noised_images_C,
             noised_images_F,
             decoded_messages_C,
             decoded_messages_R,
             decoded_messages_F,
             decoded_masks_F) = self.encoder_decoder(images, messages, masks)

            swap_mask_gt = self._compute_swap_mask(noised_images_F, encoded_images)

            # discriminator (unchanged)
            d_label_cover   = self.discriminator(images)
            d_label_encoded = self.discriminator(encoded_images.detach())

            d_loss = (
                self.criterion_MSE(
                    d_label_cover - torch.mean(d_label_encoded),
                    self.label_cover * torch.ones_like(d_label_cover)
                ) +
                self.criterion_MSE(
                    d_label_encoded - torch.mean(d_label_cover),
                    self.label_encoded * torch.ones_like(d_label_encoded)
                )
            )

            # encoder-decoder losses
            g_label_cover   = self.discriminator(images)
            g_label_encoded = self.discriminator(encoded_images)
            g_loss_on_discriminator = (
                self.criterion_MSE(
                    g_label_cover - torch.mean(g_label_encoded),
                    self.label_encoded * torch.ones_like(g_label_cover)
                ) +
                self.criterion_MSE(
                    g_label_encoded - torch.mean(g_label_cover),
                    self.label_cover * torch.ones_like(g_label_encoded)
                )
            )

            g_loss_on_encoder_MSE   = self.criterion_MSE(encoded_images, images)
            g_loss_on_encoder_LPIPS = torch.mean(self.criterion_LPIPS(encoded_images, images))

            g_loss_on_decoder_C = self.criterion_MSE(decoded_messages_C, messages)
            g_loss_on_decoder_R = self.criterion_MSE(decoded_messages_R, messages)
            g_loss_on_decoder_F = self.criterion_MSE(decoded_messages_F, torch.zeros_like(messages))

            g_loss_on_decoder_F_spatial = self.criterion_BCE(decoded_masks_F, swap_mask_gt)

            # validation total loss (discriminator excluded for stability, unchanged)
            g_loss = (
                0 * g_loss_on_discriminator
                + self.encoder_weight   * g_loss_on_encoder_LPIPS
                + self.decoder_weight_C * g_loss_on_decoder_C
                + self.decoder_weight_R * g_loss_on_decoder_R
                + self.decoder_weight_F * g_loss_on_decoder_F
                + self.mask_weight      * g_loss_on_decoder_F_spatial
            )

            psnr = -kornia.losses.psnr_loss(encoded_images.detach(), images, 2)
            ssim = 1 - 2 * kornia.losses.ssim_loss(
                encoded_images.detach(), images, window_size=11, reduction="mean"
            )

        error_rate_C = self.decoded_message_error_rate_batch(messages, decoded_messages_C)
        error_rate_R = self.decoded_message_error_rate_batch(messages, decoded_messages_R)
        error_rate_F = self.decoded_message_error_rate_batch(messages, decoded_messages_F)
        iou_F        = self._compute_iou(decoded_masks_F, swap_mask_gt)

        result = {
            "g_loss":                        g_loss,
            "error_rate_C":                  error_rate_C,
            "error_rate_R":                  error_rate_R,
            "error_rate_F":                  error_rate_F,
            "psnr":                          psnr,
            "ssim":                          ssim,
            "g_loss_on_discriminator":       g_loss_on_discriminator,
            "g_loss_on_encoder_MSE":         g_loss_on_encoder_MSE,
            "g_loss_on_encoder_LPIPS":       g_loss_on_encoder_LPIPS,
            "g_loss_on_decoder_C":           g_loss_on_decoder_C,
            "g_loss_on_decoder_R":           g_loss_on_decoder_R,
            "g_loss_on_decoder_F":           g_loss_on_decoder_F,
            "g_loss_on_decoder_F_spatial":   g_loss_on_decoder_F_spatial,
            "iou_F":                         iou_F,
            "d_loss":                        d_loss,
        }

        # noised_images_C used for saved image grids (same as original)
        return result, (images, encoded_images, noised_images_C)

    # ──────────────────────────────────────────────────────────────────────────
    # model I/O (unchanged)
    # ──────────────────────────────────────────────────────────────────────────

    def save_model(self, path_encoder_decoder: str, path_discriminator: str):
        torch.save(self.encoder_decoder.module.state_dict(), path_encoder_decoder)
        torch.save(self.discriminator.module.state_dict(),   path_discriminator)

    def load_model(self, path_encoder_decoder: str, path_discriminator: str):
        self.load_model_ed(path_encoder_decoder)
        self.load_model_dis(path_discriminator)

    def load_model_ed(self, path_encoder_decoder: str):
        # strict=False means old checkpoints (without decoder_F_spatial) still load fine
        self.encoder_decoder.module.load_state_dict(
            torch.load(path_encoder_decoder), strict=False
        )

    def load_model_dis(self, path_discriminator: str):
        self.discriminator.module.load_state_dict(torch.load(path_discriminator))
