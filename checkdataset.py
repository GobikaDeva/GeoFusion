from datasets.dtu import DTUDataset
import torch

# Initialize loader
dataset = DTUDataset(root_dir='./data/DTU', list_file='lists/train.txt', mode='train')

print(f"Dataset Scans: {len(dataset)}")
try:
    # Try to load the first actual sample
    sample = dataset[0]
    print("--- Sample Loaded Successfully ---")
    print(f"Images Shape: {sample['imgs'].shape}") # Should be [3, 3, 120, 160] roughly
    print(f"Depth Hypotheses: {sample['depth_values'].shape}") # Should be [192]
    
    # Check if images are just zeros
    if torch.sum(sample['imgs']) == 0:
        print("CRITICAL: Images are empty/black. Check read_img logic.")
except Exception as e:
    print(f"CRITICAL ERROR: {e}")