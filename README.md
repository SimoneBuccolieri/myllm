# Progetto: Creazione di un piccolo LLM da zero

Questo è il mio progetto in cui ho provato a costruire e addestrare un piccolo modello linguistico (LLM) partendo da zero utilizzando PyTorch.

## Cosa c'è in questo repository?

- `ai_trainer.py`: È lo script principale. Contiene la definizione dell'architettura del modello (basato su Transformer) e il ciclo di addestramento (training loop). Include anche la generazione del testo finale con KV Cache!
- `dati.txt`: Il dataset di testo che ho utilizzato per "insegnare" all'IA a scrivere.
- `vocab.json`: Il file in cui viene salvato il vocabolario generato durante l'elaborazione dei dati.

## Requisiti

Per far girare questo progetto, ti serve Python installato sul computer. Ti consiglio di usare un ambiente virtuale:

```bash
# 1. Crea l'ambiente virtuale
python3 -m venv env

# 2. Attiva l'ambiente (su macOS/Linux)
source env/bin/activate

# 3. Installa PyTorch
pip install torch
```

## Come eseguirlo

Una volta installato tutto, basta lanciare lo script:

```bash
python3 ai_trainer.py
```

Vedrai il modello addestrarsi (la "Loss" o errore scenderà col passare dei giri) e alla fine proverà a completare una frase ("il gatto ") in base a quello che ha imparato!

## Cosa ho imparato
Durante questo progetto ho capito come funzionano i Transformer di base, come fare la backpropagation e aggiornare i pesi del modello. È stato fantastico vedere la loss diminuire e il modello iniziare a sputare fuori testo vagamente sensato!
