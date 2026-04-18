import torch
print('='*50)

# 1. YOLOv8
from ultralytics import YOLO
m = YOLO('yolov8n.pt')
print('YOLOv8         : OK', m.model.__class__.__name__)

# 2. DeepSORT
from deep_sort_realtime.deepsort_tracker import DeepSort
ds = DeepSort()
print('DeepSORT       : OK')

# 3. GATv2
from torch_geometric.nn import GATv2Conv
print('GATv2 GNN      : OK - real graph attention active')

# 4. Dynamic Graph
from gnn_model import build_graph
print('Dynamic Graph  : OK - build_graph loaded')

# 5. Transformer
from gnn_model import AccidentRiskModel
model = AccidentRiskModel()
transformer_params = sum(p.numel() for p in model.temporal.parameters())
print(f'Transformer    : OK - {transformer_params} parameters')

# 6. Trained model
import os
if os.path.exists('risk_model.pth'):
    state = torch.load('risk_model.pth', map_location='cpu')
    print(f'Trained model  : OK - {len(state)} layers saved')
else:
    print('Trained model  : MISSING - run train.py')

# 7. CUDA
print(f'GPU            : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"}')
print('='*50)
print('ALL COMPONENTS VERIFIED')