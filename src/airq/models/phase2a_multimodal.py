import torch
from torch import nn

from airq.models.b2_convgru import ConvGRUCell


class Phase1FrozenEncoder(nn.Module):
    def __init__(self, input_channels=9, hidden_size=32, num_layers=2):
        super().__init__()
        cells = []
        for layer in range(num_layers):
            layer_input = input_channels if layer == 0 else hidden_size
            cells.append(ConvGRUCell(layer_input, hidden_size))
        self.cells = nn.ModuleList(cells)
        
    def forward(self, x):
        states = [None] * len(self.cells)
        for step in range(x.shape[1]):
            layer_input = x[:, step]
            for layer, cell in enumerate(self.cells):
                states[layer] = cell(layer_input, states[layer])
                layer_input = states[layer]
        return states[-1]

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        
    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x)))

class Phase2AMultimodal(nn.Module):
    def __init__(self, p1_input=9, p1_hidden=32, p1_layers=2, p1_out=3, s2_in=25):
        super().__init__()
        self.temporal_encoder = Phase1FrozenEncoder(p1_input, p1_hidden, p1_layers)
        self.temporal_head = nn.Conv2d(p1_hidden, p1_out, kernel_size=1)
        
        # Freeze phase 1
        for param in self.temporal_encoder.parameters():
            param.requires_grad = False
        for param in self.temporal_head.parameters():
            param.requires_grad = False
            
        self.s2_branch = nn.Sequential(
            nn.Conv2d(s2_in, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(32),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        fusion_in = p1_hidden + 32
        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_in, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(32),
            nn.Conv2d(32, p1_out, kernel_size=1)
        )
        
        # Zero-init the final delta projection
        nn.init.zeros_(self.fusion[-1].weight)
        if self.fusion[-1].bias is not None:
            nn.init.zeros_(self.fusion[-1].bias)
        
    def load_phase1_weights(self, checkpoint_path):
        state = torch.load(checkpoint_path, map_location='cpu')
        model_state = state.get('model_state_dict', state)
        
        if "model" not in state:
            raise ValueError("Phase 1 checkpoint is missing the 'model' key")
            
        model_state = state["model"]
        enc_state = {}
        head_state = {}
        
        for k, v in model_state.items():
            if k.startswith('cells.'):
                enc_state[k] = v
            elif k.startswith('head.'):
                head_state[k.replace('head.', '')] = v
            else:
                raise ValueError(f"Unexpected key {k} in Phase 1 checkpoint")
                
        self.temporal_encoder.load_state_dict(enc_state)
        self.temporal_head.load_state_dict(head_state)
        self.temporal_encoder.load_state_dict(enc_state, strict=True)
        self.temporal_head.load_state_dict(head_state, strict=True)
        
        # Freeze phase 1
        for param in self.temporal_encoder.parameters():
            param.requires_grad = False
        for param in self.temporal_head.parameters():
            param.requires_grad = False
            
        return {
            "epoch": state.get("epoch"),
            "parameter_count": state.get("parameter_count"),
        }
        
    def forward(self, p1_x, s2_x):
        # p1_x: [B, T, C, H, W]
        # s2_x: [B, C', H, W]
        hidden = self.temporal_encoder(p1_x)
        base_pred = self.temporal_head(hidden)
        
        s2_feat = self.s2_branch(s2_x)
        
        merged = torch.cat([hidden, s2_feat], dim=1)
        delta = self.fusion(merged)
        
        return base_pred + delta

