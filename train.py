import torch
import torch.nn as nn
import torch.optim as optim
from preprocess import IDX2CHAR, get_dataloaders, VOCAB_SIZE
from model import EksikKarakterBiLSTM

BATCH_SIZE = 16
EPOCHS = 50
LR = 0.001
MAX_LEN = 50

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Eğitim {device} üzerinde yapılıyor...")

train_loader = get_dataloaders('dataset/boun_target_train.txt', 
                               batch_size=BATCH_SIZE, max_len=MAX_LEN, shuffle=True)
model = EksikKarakterBiLSTM(VOCAB_SIZE).to(device)

criterion = nn.CrossEntropyLoss(ignore_index=0)
optimizer = optim.Adam(model.parameters(), lr=LR)

# --- RÖNTGEN KODU: Eğitime girmeden önce veriyi kontrol edelim ---
inputs, targets = next(iter(train_loader))
ornek_input = "".join([IDX2CHAR.get(idx.item(), '') for idx in inputs[0] if idx.item() != 0])
ornek_target = "".join([IDX2CHAR.get(idx.item(), '') for idx in targets[0] if idx.item() != 0])

print("\n--- MODELİN GÖRDÜĞÜ VERİ ---")
print(f"GİRDİ (Source) : {ornek_input}")
print(f"HEDEF (Target) : {ornek_target}")
print("----------------------------\n")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        
        # Loss hesaplamak için tensorleri düzleştiriyoruz
        outputs = outputs.view(-1, VOCAB_SIZE)
        targets = targets.view(-1)
        
        loss = criterion(outputs, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        
    print(f"Epoch {epoch+1}/{EPOCHS} | Ortalama Kayıp (Loss): {total_loss/len(train_loader):.4f}")

torch.save(model.state_dict(), 'bilstm_model.pth')
print("Model 'bilstm_model.pth' olarak kaydedildi!")