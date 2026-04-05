import torch.nn as nn

class EksikKarakterBiLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, n_layers=2):
        super(EksikKarakterBiLSTM, self).__init__()
        
        # Karakterleri vektörlere çevirir (padding_idx=0 ile 0'ları eğitime sokmaz)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=n_layers, 
                            batch_first=True, bidirectional=True, dropout=0.2)
        
        # Çıktı katmanı (Bi-LSTM olduğu için hidden_dim * 2)
        self.fc = nn.Linear(hidden_dim * 2, vocab_size)
        
    def forward(self, x):
        embedded = self.embedding(x)
        
        lstm_out, _ = self.lstm(embedded)
        
        predictions = self.fc(lstm_out)
        
        return predictions