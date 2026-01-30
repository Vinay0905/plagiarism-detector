import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

class PlagiarismDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained('microsoft/graphcodebert-base')
        self.encoder = AutoModel.from_pretrained('microsoft/graphcodebert-base')
        self.dropout = nn.Dropout(0.1)
        self.similarity_head = nn.Sequential(
            nn.Linear(768*2, 512), nn.ReLU(), nn.Dropout(0.1), nn.Linear(512, 1)
        )
    
    def encode(self, code):
        device = next(self.parameters()).device
        inputs = self.tokenizer(code, return_tensors='pt', max_length=512, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = self.encoder(**inputs)
        return self.dropout(outputs.pooler_output)
    
    def forward(self, code1, code2):
        emb1 = self.encode(code1)
        emb2 = self.encode(code2)
        combined = torch.cat([emb1, emb2], dim=1)
        return torch.sigmoid(self.similarity_head(combined)).squeeze()

# Load model (download pytorch_model.pth first)
model = PlagiarismDetector()
model.load_state_dict(torch.load('pytorch_model.pth', map_location='cpu'))
model.eval()

# Test
original = "public int add(int a, int b) { return a + b; }"
suspect = "int sum(int x, int y) { return x + y; }"
score = model(original, suspect).item()
print(f"Score: {score:.3f} ({'PLAGIARIZED' if score > 0.5 else 'ORIGINAL'})")
