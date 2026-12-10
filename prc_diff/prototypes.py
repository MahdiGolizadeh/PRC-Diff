"""EMA semantic prototypes, updated from clean-view foreground embeddings."""
import torch
import torch.nn.functional as F

class PrototypeBank:
    def __init__(self, num_classes, dim=128, momentum=.99, device=None):
        self.values = torch.zeros(num_classes, dim, device=device)
        self.initialized = torch.zeros(num_classes, dtype=torch.bool, device=device)
        self.momentum = momentum
    @torch.no_grad()
    def update(self, embeddings, labels):
        embeddings = F.normalize(embeddings.detach(), dim=-1)
        for c in labels.unique().tolist():
            mean = F.normalize(embeddings[labels == c].mean(0), dim=0)
            if self.initialized[c]: self.values[c].mul_(self.momentum).add_(mean, alpha=1-self.momentum)
            else: self.values[c].copy_(mean); self.initialized[c] = True
            self.values[c].copy_(F.normalize(self.values[c], dim=0))
    def state_dict(self): return {"values": self.values, "initialized": self.initialized, "momentum": self.momentum}
    def load_state_dict(self, state):
        self.values.copy_(state["values"]); self.initialized.copy_(state["initialized"]); self.momentum = state["momentum"]
