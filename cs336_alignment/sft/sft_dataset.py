from typing import List

from torch.utils.data import Dataset, DataLoader
from cs336_alignment.utils import load_sft_data

def collate_fn(batch):
    prompts = [item['prompt'] for item in batch]
    responses = [item['response'] for item in batch]
    return {
        'prompts': prompts,
        'responses': responses
    }

class TrainDataset(Dataset):
    def __init__(self, 
                 data_path: str = 'data/MATH/sft.jsonl', 
                 num_entries: int = 7500,
                 records: List[dict] = None):
        
        if records is not None:
            self.data = records
        else:
            self.data = load_sft_data(num_entries=num_entries, data_path=data_path)   


    @classmethod
    def from_prompts_and_responses(cls, prompts, responses):
        records = []
        for (prompt, response) in zip(prompts, responses):
            record = {
                "input": prompt,
                "output": response
            }
            records.append(record)
        return cls(records=records)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        return {
            "prompt": item['input'],
            'response': item['output']
        }

if __name__ == '__main__':
    dataset = TrainDataset()
    print(len(dataset))

    