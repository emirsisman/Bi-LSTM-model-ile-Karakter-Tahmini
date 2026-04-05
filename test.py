import torch
from preprocess import get_dataloaders, VOCAB_SIZE, CHAR2IDX, IDX2CHAR
from model import EksikKarakterBiLSTM

MAX_LEN = 50
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Modeli Yükle
model = EksikKarakterBiLSTM(VOCAB_SIZE).to(device)
model.load_state_dict(torch.load('bilstm_model.pth', map_location=device))
model.eval()
print("Model başarıyla yüklendi!")

# 2. Test Verisi ile Değerlendirme
def test_loss_hesapla():
    test_loader = get_dataloaders('dataset/boun_target_test.txt', 
                                  batch_size=64, max_len=MAX_LEN, shuffle=False)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=0)
    total_loss = 0
    
    with torch.no_grad(): # Test sırasında gradient hesaplanmaz
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs.view(-1, VOCAB_SIZE), targets.view(-1))
            total_loss += loss.item()
            
    print(f"Test Seti Ortalama Kaybı: {total_loss/len(test_loader):.4f}")

# 3. Canlı Tahmin Fonksiyonu
def metin_tamamla(eksik_metin):
    eksik_metin = eksik_metin.lower()
    
    # Metni tensor'a çevir
    input_seq = [CHAR2IDX.get(c, 0) for c in eksik_metin]
    if len(input_seq) < MAX_LEN:
        input_seq.extend([0] * (MAX_LEN - len(input_seq)))
    else:
        input_seq = input_seq[:MAX_LEN]
        
    input_tensor = torch.tensor([input_seq], dtype=torch.long).to(device)
    
    # Tahmin et
    with torch.no_grad():
        output = model(input_tensor)
        
    # En yüksek olasılıklı ID'leri al
    pred_ids = torch.argmax(output, dim=2).squeeze().tolist()
    
    # AKILLI BİRLEŞTİRME: Sadece '_' olan yerlerde modelin tahminini kullan
    tahmin_edilen = ""
    for i, orijinal_karakter in enumerate(eksik_metin):
        # Kırpılma (MAX_LEN) sınırını aşmamak için kontrol
        if i >= MAX_LEN: break 
        
        if orijinal_karakter == '_':
            # Eğer o sırada tahmin edilen ID sözlükte varsa ekle, yoksa '?' koy
            tahmin_edilen += IDX2CHAR.get(pred_ids[i], '?')
        else:
            # Zaten bilinen harfi aynen bırak
            tahmin_edilen += orijinal_karakter
            
    print(f"Girdi  : {eksik_metin}")
    print(f"Tahmin : {tahmin_edilen}")
    print("-" * 30)

# Çalıştırma kısımları
if __name__ == "__main__":
    # Test veri setindeki başarısını görmek istersen:
    # test_loss_hesapla() 
    
    #test_loss_hesapla()

    metin_tamamla("_elam b_n e_ir")
    metin_tamamla("p_t_on il_ k_d yazma_ ç_k zev_li")
    metin_tamamla("t_rk_ye u_aşı_ a_ında ç_k ge_iş_i")