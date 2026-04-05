import re
import random
import torch
from torch.utils.data import Dataset, DataLoader

# Sözlüğümüz aynı kalıyor
HARFLER = " abcdefghijklmnopqrstuvwxyzçğıöşü_"
CHAR2IDX = {'<PAD>': 0}
CHAR2IDX.update({char: i+1 for i, char in enumerate(HARFLER)})
IDX2CHAR = {i: char for char, i in CHAR2IDX.items()}
VOCAB_SIZE = len(CHAR2IDX)

def tek_dosya_oku(dosya_yolu):
    """Sadece hedef (orijinal) dosyayı okur ve temizler."""
    temiz_satirlar = []
    with open(dosya_yolu, 'r', encoding='utf-8') as f:
        for satir in f:
            satir = satir.lower()
            # Sadece harfler ve boşluklar kalsın
            satir = re.sub(r'[^a-zçğıöşü\s]', '', satir)
            satir = re.sub(r'\s+', ' ', satir).strip()
            
            if satir:
                temiz_satirlar.append(satir)
                
    return temiz_satirlar

class BounKarakterDataset(Dataset):
    def __init__(self, target_cumleler, max_len=50, mask_orani=0.15):
        self.target_cumleler = target_cumleler
        self.max_len = max_len
        self.mask_orani = mask_orani # %15 ihtimalle harfleri silecek
        
    def __len__(self):
        return len(self.target_cumleler)
    
    def __getitem__(self, idx):
        # 1. Sadece orijinal cümleyi alıyoruz (Örn: "selam ben emir")
        target_cumle = self.target_cumleler[idx]
        
        # 2. Anlık (Dinamik) olarak eksik karakterli cümleyi KENDİMİZ üretiyoruz
        source_chars = []
        for c in target_cumle:
            # Boşlukları maskeleme, harfleri %15 ihtimalle '_' yap
            if c != ' ' and random.random() < self.mask_orani:
                source_chars.append('_')
            else:
                source_chars.append(c)
                
        # 3. ID'lere çevirme
        input_seq = [CHAR2IDX.get(c, 0) for c in source_chars]
        target_seq = [CHAR2IDX.get(c, 0) for c in target_cumle]
        
        # 4. Bağımsız Padding (Doldurma / Kırpma)
        if len(input_seq) < self.max_len:
            input_seq.extend([0] * (self.max_len - len(input_seq)))
        else:
            input_seq = input_seq[:self.max_len]
            
        if len(target_seq) < self.max_len:
            target_seq.extend([0] * (self.max_len - len(target_seq)))
        else:
            target_seq = target_seq[:self.max_len]
            
        return torch.tensor(input_seq, dtype=torch.long), torch.tensor(target_seq, dtype=torch.long)

def get_dataloaders(target_path, batch_size=32, max_len=50, shuffle=True):
    """SADECE TARGET dosyasını alıp DataLoader döndürür."""
    # Artık source_path almıyoruz, sildik!
    targets = tek_dosya_oku(target_path)
    print(f"[{target_path}] Yüklenen orijinal cümle sayısı: {len(targets)}")
    
    dataset = BounKarakterDataset(targets, max_len=max_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return dataloader