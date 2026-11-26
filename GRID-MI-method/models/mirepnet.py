"""MIRepNet architecture used for frozen features and downstream fine-tuning.

The downstream path sets pretrainmode=False and returns pooled representations
with class logits. Reconstruction branches are retained for weight/architecture
compatibility; the GRID-MI pipeline does not perform foundation-model pretraining."""
# Third-party source and license: see THIRD_PARTY_NOTICES.txt.

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange
from einops.layers.torch import Rearrange


class PatchEmbedding(nn.Module):
    """Convert (B, 45, time) channel-template trials into temporal patch tokens."""

    def __init__(self, embed_dim=128, num_channels=45):
        super().__init__()
        self.num_channels = num_channels
        self.embed_dim = embed_dim
        self.conv1 = nn.Conv2d(1, 64, kernel_size=(1, 25), stride=(1, 1))
        self.conv2 = nn.Conv2d(64, 128, kernel_size=(self.num_channels, 1), stride=(1, 1))
        self.bn = nn.BatchNorm2d(128)
        self.elu = nn.ELU()
        self.pool = nn.AvgPool2d(kernel_size=(1, 75), stride=(1, 15))
        self.dropout = nn.Dropout(0.5)
        self.projection = nn.Sequential(
            nn.Conv2d(128, embed_dim, (1, 1), stride=(1, 1)), Rearrange('b e (h) (w) -> b (h w) e')
        )
        # Retain this parameter name for compatibility with pretrained state dictionaries.
        self.chan_embed = nn.Embedding(45, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.bn(x)
        x = self.elu(x)
        x = self.pool(x)
        x = self.dropout(x)
        x = self.projection(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        queries = rearrange(self.queries(x), 'b n (h d) -> b h n d', h=self.num_heads)
        keys = rearrange(self.keys(x), 'b n (h d) -> b h n d', h=self.num_heads)
        values = rearrange(self.values(x), 'b n (h d) -> b h n d', h=self.num_heads)
        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)
        if mask is not None:
            fill_value = torch.finfo(energy.dtype).min
            energy = energy.masked_fill(~mask, fill_value)
        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum('bhal, bhlv -> bhav', att, values)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.projection(out)
        return out


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x


class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class TransformerEncoderBlock(nn.Sequential):
    def __init__(self, emb_size, num_heads=8, drop_p=0.5, forward_expansion=4, forward_drop_p=0.5):
        super().__init__(
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    MultiHeadAttention(emb_size, num_heads, drop_p),
                    nn.Dropout(drop_p),
                )
            ),
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    FeedForwardBlock(emb_size, expansion=forward_expansion, drop_p=forward_drop_p),
                    nn.Dropout(drop_p),
                )
            ),
        )


class TransformerEncoder(nn.Sequential):
    def __init__(self, depth, emb_size, dropout=0.5):
        super().__init__(*[TransformerEncoderBlock(emb_size, drop_p=dropout) for _ in range(depth)])


class TemporalDecoder(nn.Module):
    def __init__(self, emb_size=64, depth=2, pretrain=None, **kwargs):
        super().__init__()
        self.transformer = TransformerEncoder(depth, emb_size)

    def forward(self, x):
        x = self.transformer(x)
        return x


class MIRepNet(nn.Module):

    """MIRepNet encoder and task head, with a retained pretraining-compatible branch."""

    def __init__(
        self, emb_size=128, depth=6, n_classes=2, mask_ratio=0.5, pretrain=None, pretrainmode=False
    ):
        super().__init__()
        self.pretrainmode = pretrainmode
        self.embedding = PatchEmbedding(embed_dim=emb_size)
        self.transformer = TransformerEncoder(depth, emb_size, dropout=0.5)
        self.clshead = nn.Linear(emb_size, n_classes)
        self.mask_ratio = mask_ratio
        if pretrain is not None:
            self.init_from_pretrained(pretrain)
        if self.pretrainmode:
            self.mask_token = nn.Parameter(torch.randn(1, 1, emb_size))
            self.decoder = TemporalDecoder(emb_size=emb_size, depth=2)

    def random_masking(self, x, mask_ratio=0.5):
        """Replace random tokens for the retained pretraining branch; unused in fine-tuning."""
        (B, L, D) = x.shape
        len_keep = int(L * (1 - mask_ratio))
        noise = torch.rand(B, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
        mask_tokens = self.mask_token.repeat(B, L - len_keep, 1)
        x_masked = torch.cat([x_masked, mask_tokens], dim=1)
        x_masked = torch.gather(x_masked, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, D))
        mask = torch.zeros([B, L], device=x.device)
        mask[:, :len_keep] = 1
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return (x_masked, mask, ids_restore)

    def forward(self, x):
        """Encode (B, 45, time) EEG after EA and channel-template interpolation.

        The downstream path returns (B, emb_size) pooled features and
        (B, n_classes) logits. The pretraining branch has a different output contract.
        """
        original_x = self.embedding(x)
        if self.pretrainmode:
            (x_masked, mask, ids_restore) = self.random_masking(
                original_x, mask_ratio=self.mask_ratio
            )
            encoded = self.transformer(x_masked)
            reconstructed = self.decoder(encoded)
            cls_output = self.clshead(torch.mean(encoded, dim=1))
            return (cls_output, original_x, reconstructed, None)
        else:
            transformed = self.transformer(original_x)
            pooled = torch.mean(transformed, dim=1)
            cls_output = self.clshead(pooled)
            return (pooled, cls_output)

    def init_from_pretrained(self, pretrained_path, freeze_encoder=False, strict=True):
        """Load compatible weights while requiring complete active encoder coverage.

        A task head with a different class count may remain randomly initialized.
        Model layer names are preserved so original checkpoints remain loadable.
        """
        pretrained_dict = torch.load(pretrained_path, map_location='cpu')
        model_dict = self.state_dict()
        pretrained_dict = {
            k: v
            for (k, v) in pretrained_dict.items()
            if k in model_dict and v.shape == model_dict[k].shape
        }
        # A partially matched encoder would silently mix pretrained and random layers.
        # The unused channel embedding and task-specific classifier may differ.
        required = {
            key
            for key in model_dict
            if key.startswith(('embedding.', 'transformer.'))
            and key != 'embedding.chan_embed.weight'
        }
        missing = sorted(required - pretrained_dict.keys())
        if missing:
            raise ValueError(
                f'Incomplete MIRepNet encoder checkpoint: {len(missing)} missing or incompatible '
                f'tensors (first: {missing[:5]}). Check embedding size, depth and checkpoint format.'
            )
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict, strict=strict)
        if freeze_encoder:
            for (name, param) in self.named_parameters():
                if 'embedding' in name or 'transformer' in name:
                    param.requires_grad = False
        print(f'Loaded {len(pretrained_dict)}/{len(model_dict)} parameters from pretrained model')
