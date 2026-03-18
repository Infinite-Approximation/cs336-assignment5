from torch.utils.data import Dataset, DataLoader
from cs336_alignment.utils import load_sft_data

def collate_fn(batch):
    prompts = [item['prompt'] for item in batch]
    responses = [item['response'] for item in batch]
    return {
        'prompts': prompts,
        'responses': responses
    }

class SFTDataset(Dataset):
    def __init__(self, 
                 data_path: str = 'data/MATH', 
                 num_entries: int = 7500):
        self.data = load_sft_data(num_entries=num_entries, data_dir=data_path)        

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        return {
            "prompt": item['input'],
            'response': item['output']
        }

if __name__ == '__main__':
    sft_dataset = SFTDataset()
    print(len(sft_dataset))

    