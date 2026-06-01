import torch
import torch.nn as nn
from torch.nn import functional as F
import os

# 1. HARDWARE SELECTION: Diciamo a PyTorch di usare la GPU del Mac (Metal/MPS)
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"[INFO] Sto usando l'hardware: {device if device=='mps' else 'CPU'}")

# 2. CARICAMENTO DATI
with open('dati.txt', 'r', encoding='utf-8') as f:
    testo = f.read()

# 3. TOKENIZZATORE ARTIGIANALE (A livello di singoli caratteri per semplicità)
caratteri = sorted(list(set(testo)))
dim_vocabolario = len(caratteri)
stringa_a_numeri = { ch:i for i,ch in enumerate(caratteri) }
numeri_a_stringa = { i:ch for i,ch in enumerate(caratteri) }
encode = lambda s: [stringa_a_numeri[c] for c in s]
decode = lambda l: ''.join([numeri_a_stringa[i] for i in l])

# Trasformiamo l'intero libro di testo in numeri
dati_ottimizzati = torch.tensor(encode(testo), dtype=torch.long)

# 4. IPERPARAMETRI DEL MODELLO (Il design)
dim_embedding = 64  # Al posto di 768 di GPT-2, usiamo 32 assi cartesiani
lunghezza_contesto = 16 # Quanti caratteri può "tenere in mente" contemporaneamente
punti_totali = len(dati_ottimizzati)

# 5. ARCHITETTURA DEL MODELLO (Un mini-Transformer a 1 Layer)
class MiniLLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(dim_vocabolario, dim_embedding)
        
        # I tre proiettori lineari per l'Attention
        self.query_layer = nn.Linear(dim_embedding, dim_embedding, bias=False)
        self.key_layer   = nn.Linear(dim_embedding, dim_embedding, bias=False)
        self.value_layer = nn.Linear(dim_embedding, dim_embedding, bias=False)
        
        # Layer di normalizzazione (RMSNorm semplificato) per evitare che i numeri esplodano
        self.ln = nn.LayerNorm(dim_embedding)
        self.lm_head = nn.Linear(dim_embedding, dim_vocabolario)

    def forward(self, idx, targets=None, past_key_values=None):
        B, T = idx.shape
        
        # Estragguamo l'embedding del carattere attuale
        x = self.token_embedding_table(idx)
        x = self.ln(x) # Normalizziamo per stabilizzare i gradienti
        
        # Calcoliamo Query, Key e Value per il carattere corrente
        q = self.query_layer(x)
        k = self.key_layer(x)
        v = self.value_layer(x)
        
        # --- LOGICA DELLA KV CACHE ---
        if past_key_values is not None:
            # Recuperiamo le Key e i Value delle lettere passate dalla cache
            past_k, past_v = past_key_values
            # APPEND (Concatenazione): Attacchiamo la nuova Key e il nuovo Value a quelli vecchi
            k = torch.cat((past_k, k), dim=1)
            v = torch.cat((past_v, v), dim=1)
        
        # Memorizziamo lo stato corrente da restituire al ciclo di generazione
        current_key_values = (k.detach(), v.detach())
        # -----------------------------
        
        # L'Incontro: Ora la Query del carattere attuale si scontra con TUTTE le Key (vecchie + nuova)
        punteggi_incontro = q @ k.transpose(-2, -1)
        
        # Scala matematica per evitare la saturazione della Softmax
        punteggi_incontro = punteggi_incontro / (dim_embedding ** 0.5)
        
        # Se stiamo addestrando, applichiamo la maschera causale. 
        # Se stiamo usando la cache con un solo nuovo token alla volta, la maschera non serve più!
        if past_key_values is None:
            tril = torch.tril(torch.ones(T, T, device=device))
            punteggi_incontro = punteggi_incontro.masked_fill(tril == 0, float('-inf'))
            
        pesi_attention = F.softmax(punteggi_incontro, dim=-1)
        contesto_fuso = pesi_attention @ v
        
        logits = self.lm_head(contesto_fuso)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))
            
        return logits, loss, current_key_values

    def genera_con_cache(self, idx, max_nuovi_token):
        # Inizializziamo la cache vuota
        kv_cache = None
        
        # Il primo giro elabora tutto il prompt iniziale (Fase di Prefill)
        logits, _, kv_cache = self(idx, past_key_values=kv_cache)
        logits = logits[:, -1, :]
        probabilita = F.softmax(logits, dim=-1)
        prossimo_token = torch.multinomial(probabilita, num_samples=1)
        idx = torch.cat((idx, prossimo_token), dim=1)
        
        # I giri successivi usano la KV Cache (Fase di Decoding)
        for _ in range(max_nuovi_token - 1):
            # PASSIAMO SOLO L'ULTIMO TOKEN GENERATO! Non tutta la storia.
            ultimo_token = idx[:, -1:] 
            
            # Interroghiamo il modello passandogli il singolo token e la cache accumulata
            logits, _, kv_cache = self(ultimo_token, past_key_values=kv_cache)
            
            logits = logits[:, -1, :]
            probabilita = F.softmax(logits, dim=-1)
            prossimo_token = torch.multinomial(probabilita, num_samples=1)
            
            # Appendiamo il risultato alla lista totale dei caratteri
            idx = torch.cat((idx, prossimo_token), dim=1)
            
        return idx

# Inizializziamo il modello e lo spediamo sulla GPU del Mac
modello = MiniLLM().to(device)
ottimizzatore = torch.optim.AdamW(modello.parameters(), lr=5e-3)

# 6. IL CICLO DI ADDESTRAMENTO (La Backpropagation)
print("[START] Inizio addestramento del modello...")
modello.train()

# Creiamo i pacchetti di dati (Batch) per l'addestramento
def prendi_pacchetto():
    ix = torch.randint(len(dati_ottimizzati) - lunghezza_contesto, (32,))
    x = torch.stack([dati_ottimizzati[i:i+lunghezza_contesto] for i in ix])
    y = torch.stack([dati_ottimizzati[i+1:i+lunghezza_contesto+1] for i in ix])
    return x.to(device), y.to(device)

for giro in range(5000): # Il loop deterministico che corregge i numeri
    xb, yb = prendi_pacchetto()
    logits, loss, _ = modello(xb, yb)
    
    ottimizzatore.zero_grad(set_to_none=True)
    loss.backward() # BACKPROPAGATION: Calcola le derivate dell'errore
    ottimizzatore.step() # Corregge i pesi del modello
    
    if giro % 1000 == 0:
        print(f"Giro {giro:4d} | Valore dell'errore (Loss): {loss.item():.4f}")

print("[FINISH] Addestramento completato!")

# 7. INFERENZA FINALE: Mettiamo alla prova l'IA
modello.eval()
prompt_iniziale = "il gatto "
input_codificato = torch.tensor([encode(prompt_iniziale)], dtype=torch.long, device=device)

print(f"\nPrompt iniziale dato all'IA: '{prompt_iniziale}'")
# CHIAMIAMO LA FUNZIONE CON LA CACHE!
risultato_numerico = modello.genera_con_cache(input_codificato, max_nuovi_token=100)[0].tolist()
testo_generato = decode(risultato_numerico)
print(f"Testo generato dall'IA con KV Cache:\n{testo_generato}")