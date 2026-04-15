from . import *
from .Encoder_U import DW_Encoder
from .Decoder_U import DW_Decoder
from .Decoder_Spatial import SpatialDecoder_F
from .Random_Noise import Random_Noise


class DW_EncoderDecoder(nn.Module):
    """
    Full encoder → noise → decoder pipeline.

    Forward returns 7 tensors (was 5 in original SepMark):
        encoded_image      : watermarked image
        noised_image_C     : encoded image after a random common/clean noise (for display)
        noised_image_F     : encoded image after a deepfake attack
        decoded_message_C  : message recovered from noised_image_C  (DW_Decoder)
        decoded_message_R  : message recovered from noised_image_R  (DW_Decoder, shared weights)
        decoded_message_F  : message recovered from noised_image_F  (DW_Decoder, shared weights)
        decoded_mask_F     : spatial manipulation map from noised_image_F  (SpatialDecoder_F)
                             shape (B, 1, H, W), values in [0,1]
    """

    def __init__(self, message_length, noise_layers_R, noise_layers_F,
                 attention_encoder, attention_decoder):
        super(DW_EncoderDecoder, self).__init__()

        # ── original SepMark components (unchanged) ──────────────────────────
        self.encoder   = DW_Encoder(message_length, attention=attention_encoder)
        self.noise     = Random_Noise(
            noise_layers_R + noise_layers_F,
            len(noise_layers_R),
            len(noise_layers_F)
        )
        self.decoder_C  = DW_Decoder(message_length, attention=attention_decoder)
        self.decoder_RF = DW_Decoder(message_length, attention=attention_decoder)

        # ── novelty: spatial tamper-localization decoder ──────────────────────
        self.decoder_F_spatial = SpatialDecoder_F(attention=attention_decoder)

    def forward(self, image, message, mask):
        # 1. embed watermark
        encoded_image = self.encoder(image, message)

        # 2. apply noise (unchanged — returns three distorted copies)
        noised_image_C, noised_image_R, noised_image_F = self.noise(
            [encoded_image, image, mask]
        )

        # 3. bit-level decoders (original SepMark branches, fully unchanged)
        decoded_message_C = self.decoder_C(noised_image_C)
        decoded_message_R = self.decoder_RF(noised_image_R)
        decoded_message_F = self.decoder_RF(noised_image_F)

        # 4. spatial decoder — new branch, runs on the face-swapped copy
        decoded_mask_F = self.decoder_F_spatial(noised_image_F)

        return (encoded_image,
                noised_image_C,
                noised_image_F,
                decoded_message_C,
                decoded_message_R,
                decoded_message_F,
                decoded_mask_F)
