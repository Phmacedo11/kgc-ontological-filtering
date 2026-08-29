import torch
import torch.nn as nn
import torch.nn.functional as F


class RGATLayer(nn.Module):
    """
    Single RGAT layer following equations 2-5 of Chen et al. (2021).
    """

    def __init__(self, entity_dim, relation_dim, num_channels):
        super().__init__()
        self.num_channels = num_channels
        self.channel_dim = entity_dim // num_channels

        assert entity_dim % num_channels == 0, "entity_dim must be divisible by num_channels"

        # W_e^k and W_r^k : project entities/relations into each channel's subspace
        self.entity_proj = nn.ModuleList([
            nn.Linear(entity_dim, self.channel_dim, bias=False)
            for _ in range(num_channels)
        ])
        self.relation_proj = nn.ModuleList([
            nn.Linear(relation_dim, self.channel_dim, bias=False)
            for _ in range(num_channels)
        ])

        # f^k : feedforward attention scorer per channel (eq. 2)
        # input is concat(e_v^k, r_i^k, e_u^k) -> 3 * channel_dim
        self.att_fn = nn.ModuleList([
            nn.Linear(3 * self.channel_dim, 1, bias=False)
            for _ in range(num_channels)
        ])

        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, entity_emb, relation_emb, edge_index, edge_type):
        """
        entity_emb:   (num_entities, entity_dim)
        relation_emb: (num_relations, relation_dim)
        edge_index:   (2, num_edges) -- edge_index[0] = source (v), edge_index[1] = neighbor (u)
        edge_type:    (num_edges,)   -- relation id for each edge
        """
        src, dst = edge_index[0], edge_index[1]  # src = v (target node), dst = u (neighbor)
        num_entities = entity_emb.size(0)

        channel_outputs = []

        for k in range(self.num_channels):
            # project everything into this channel's subspace
            e_all_k = self.entity_proj[k](entity_emb)        # (num_entities, channel_dim)
            r_all_k = self.relation_proj[k](relation_emb)     # (num_relations, channel_dim)

            e_v_k = e_all_k[src]          # (num_edges, channel_dim) -- target node features
            e_u_k = e_all_k[dst]          # (num_edges, channel_dim) -- neighbor features
            r_i_k = r_all_k[edge_type]    # (num_edges, channel_dim) -- relation features per edge

            # eq. 2: att_viu^k = f^k([e_v^k || r_i^k || e_u^k])
            concat_features = torch.cat([e_v_k, r_i_k, e_u_k], dim=-1)  # (num_edges, 3*channel_dim)
            att_raw = self.leaky_relu(self.att_fn[k](concat_features)).squeeze(-1)  # (num_edges,)

            # eq. 3: softmax over all neighbors of each target node v
            att_norm = self._softmax_per_node(att_raw, src, num_entities)

            # eq. 4: aggregate weighted messages -> e_v^(k) = sum_u [alpha * (e_u^k * r_i^k)]
            messages = att_norm.unsqueeze(-1) * (e_u_k * r_i_k)  # (num_edges, channel_dim)
            aggregated = torch.zeros(num_entities, self.channel_dim, device=entity_emb.device)
            aggregated.index_add_(0, src, messages)

            channel_outputs.append(F.relu(aggregated))

        # eq. 5: concatenate all K channels
        return torch.cat(channel_outputs, dim=-1)  # (num_entities, entity_dim)

    @staticmethod
    def _softmax_per_node(att_raw, src, num_entities):
        """
        Softmax normalization grouped by target node (eq. 3).
        Uses the standard 'softmax per group' trick: subtract max for stability,
        exponentiate, sum per group, divide.
        """
        att_max = torch.zeros(num_entities, device=att_raw.device).scatter_reduce(
            0, src, att_raw, reduce="amax", include_self=False
        )
        att_shifted = att_raw - att_max[src]
        att_exp = torch.exp(att_shifted)

        att_sum = torch.zeros(num_entities, device=att_raw.device)
        att_sum.index_add_(0, src, att_exp)

        return att_exp / (att_sum[src] + 1e-16)


class RGATEncoder(nn.Module):
    def __init__(self, num_entities, num_relations, entity_dim, relation_dim, num_channels, num_layers=1):
        super().__init__()
        self.entity_emb = nn.Embedding(num_entities, entity_dim)
        self.relation_emb = nn.Embedding(num_relations, relation_dim)

        nn.init.xavier_uniform_(self.entity_emb.weight)
        nn.init.xavier_uniform_(self.relation_emb.weight)

        self.layers = nn.ModuleList([
            RGATLayer(entity_dim, relation_dim, num_channels)
            for _ in range(num_layers)
        ])

    def forward(self, edge_index, edge_type):
        e = self.entity_emb.weight
        r = self.relation_emb.weight
        for layer in self.layers:
            e = layer(e, r, edge_index, edge_type)
        return e  # final entity embeddings, (num_entities, entity_dim)


class RotatEDecoder(nn.Module):
    """
    RotatE scoring function: score(h, r, t) = -|| h ∘ r - t ||
    implemented in a "pseudo-complex" way by splitting the embedding
    dimension in half (real part / imaginary part).
    """

    def __init__(self, num_relations, relation_dim):
        super().__init__()
        self.relation_phase = nn.Embedding(num_relations, relation_dim // 2)
        nn.init.uniform_(self.relation_phase.weight, 0, 2 * 3.14159265)

    def forward(self, h_emb, r_idx, t_emb):
        """
        h_emb, t_emb: (batch, entity_dim) -- entity_dim must be even
        r_idx: (batch,) relation indices
        """
        dim = h_emb.size(-1) // 2
        h_re, h_im = h_emb[..., :dim], h_emb[..., dim:]
        t_re, t_im = t_emb[..., :dim], t_emb[..., dim:]

        phase = self.relation_phase(r_idx)  # (batch, dim)
        r_re, r_im = torch.cos(phase), torch.sin(phase)

        # complex multiplication: h ∘ r
        hr_re = h_re * r_re - h_im * r_im
        hr_im = h_re * r_im + h_im * r_re

        diff_re = hr_re - t_re
        diff_im = hr_im - t_im

        score = -torch.sqrt(diff_re ** 2 + diff_im ** 2 + 1e-9).sum(dim=-1)
        return score


class RGATRotatE(nn.Module):
    def __init__(self, num_entities, num_relations, entity_dim=32, relation_dim=32, num_channels=4, num_layers=1):
        super().__init__()
        assert entity_dim % 2 == 0, "entity_dim must be even for RotatE"
        self.encoder = RGATEncoder(num_entities, num_relations, entity_dim, relation_dim, num_channels, num_layers)
        self.decoder = RotatEDecoder(num_relations, relation_dim)

    def encode(self, edge_index, edge_type):
        return self.encoder(edge_index, edge_type)

    def score(self, entity_emb, h_idx, r_idx, t_idx):
        h_emb = entity_emb[h_idx]
        t_emb = entity_emb[t_idx]
        return self.decoder(h_emb, r_idx, t_emb)