"""Shared CBraMod task head for the four MI tasks.

All tasks use five 200-sample patches per channel. Only the recorded channel
count and number of classes differ; parameter names retain checkpoint compatibility.
Freezing is controlled by the extraction or training caller.
"""
# Third-party source and license: see THIRD_PARTY_NOTICES.txt.

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange
from models.cbramod import CBraMod


TASK_CHANNELS = {
    'BNCI2014_001': 22,
    'BNCI2014_001-4': 22,
    'BNCI2014_004': 3,
    'BNCI2015_001': 13,
}


class CBraModClassifier(nn.Module):
    """Attach the configured classifier to pretrained channel-by-patch features."""

    def __init__(self, param):
        super(CBraModClassifier, self).__init__()
        if param.dataset_name not in TASK_CHANNELS:
            raise ValueError(f'Unsupported MI dataset: {param.dataset_name}')
        channels = TASK_CHANNELS[param.dataset_name]
        self.backbone = CBraMod(
            in_dim=200,
            out_dim=200,
            d_model=200,
            dim_feedforward=800,
            seq_len=30,
            n_layer=12,
            nhead=8,
        )
        if param.use_pretrained_weights:
            map_location = 'cpu'
            self.backbone.load_state_dict(
                torch.load(param.foundation_dir, map_location=map_location)
            )
            print('Pretrained weights loaded')
        self.backbone.proj_out = nn.Identity()
        if param.classifier == 'avgpooling_patch_reps':
            self.classifier = nn.Sequential(
                Rearrange('b c s d -> b d c s'),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(200, param.num_of_classes),
            )
        elif param.classifier == 'all_patch_reps_onelayer':
            self.classifier = nn.Sequential(
                Rearrange('b c s d -> b (c s d)'), nn.Linear(channels * 5 * 200, param.num_of_classes)
            )
        elif param.classifier == 'all_patch_reps_twolayer':
            self.classifier = nn.Sequential(
                Rearrange('b c s d -> b (c s d)'),
                nn.Linear(channels * 5 * 200, 200),
                nn.ELU(),
                nn.Dropout(param.dropout),
                nn.Linear(200, param.num_of_classes),
            )
        elif param.classifier == 'all_patch_reps':
            self.classifier = nn.Sequential(
                Rearrange('b c s d -> b (c s d)'),
                nn.Linear(channels * 5 * 200, 4 * 200),
                nn.ELU(),
                nn.Dropout(param.dropout),
                nn.Linear(4 * 200, 200),
                nn.ELU(),
                nn.Dropout(param.dropout),
                nn.Linear(200, param.num_of_classes),
            )

        else:
            raise ValueError(f'Unsupported CBraMod classifier: {param.classifier}')

    def forward(self, x):
        """Return encoder features and task logits for (B, channels, 1000) trials.

        Features have shape (B, channels, 5, 200); logits have shape
        (B, num_classes). Extraction flattens only the features.
        """
        (bz, ch_num, points) = x.shape
        x_1 = x.reshape(bz, ch_num, 5, 200)
        feats = self.backbone(x_1)
        out = self.classifier(feats)
        return (feats, out)
