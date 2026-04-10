# 🗡️ Protocollo SINTESI: Genesi

![WhatsApp Image 2026-04-10 at 17 01 01](https://github.com/user-attachments/assets/5f293cb6-a536-4170-ad6a-e9096e5b77d9)

> *Sviluppo di un Agente Autonomo basato su Reinforcement Learning per dominare Hollow Knight.*

## 🧠 Il Progetto
**Protocollo SINTESI: Genesi** è un progetto sperimentale che fonde Machine Learning, Computer Vision e Modding. L'obiettivo è addestrare un'Intelligenza Artificiale a comprendere l'ambiente di gioco, reagire ai nemici e padroneggiare le complesse meccaniche di *Hollow Knight*.

L'agente non utilizza cheat o sequenze pre-registrate: "guarda" i frame del gioco, analizza la situazione in tempo reale e impara dai propri errori tramite un sistema di trial & error (Reinforcement Learning).

## 📊 Stato Attuale e Performance
Hollow Knight è un gioco punitivo, e tradurre i riflessi umani in una rete neurale richiede tempo e un'ottimizzazione chirurgica della *Reward Function*. Attualmente, nei test sui pattern di attacco e sopravvivenza, l'IA ha raggiunto la seguente milestone:

* **Percentuale massima di colpi nemici schivati: 40%** 🛡️

*Il risultato dimostra che il modulo di percezione funziona e che l'agente sta iniziando a comprendere il posizionamento spaziale. Il prossimo grande obiettivo è superare la soglia del 70% per garantire la sopravvivenza contro i boss base.*

## 🛠️ Stack Tecnologico
* **Linguaggio Core:** Python
* **Machine Learning:** PyTorch / Reinforcement Learning (es. Stable Baselines3)
* **Visione Artificiale:** OpenCV (lettura e downsampling dei frame a schermo)
* **Interfaccia Gioco:** API di modding di Hollow Knight (C# / HKTool / Scarab)

## 🚀 Come avviare l'agente (Setup Locale)

### Prerequisiti
* Hollow Knight installato e avviato (si consiglia la modalità finestra).
* Modding API e le mod necessarie per la comunicazione con l'esterno attive tramite Scarab.

### Installazione ed Esecuzione
1. **Clona questo repository ed entra nella cartella:**
   ```bash
   git clone [https://github.com/TUO-USERNAME/NOME-REPO.git](https://github.com/TUO-USERNAME/NOME-REPO.git)
   cd NOME-REPO

2. **Attiva l'ambiente virtuale (Python):**
    Scegli il comando in base al sistema operativo che stai usando in questo momento:
    Se sei su Windows (PowerShell - consigliato):

    PowerShell
   ```
    .\venv\Scripts\activate 
   ```
   
    Se sei su Windows (Prompt dei comandi classico - CMD):

   DOS
   ```
    venv\Scripts\activate
    ```
    
    Se sei su Mac o Linux:
   
   Bash
    ```
    source venv/bin/activate
    ```
    
Saprai che l'attivazione è riuscita se vedrai comparire la scritta (venv) tra parentesi all'inizio della riga del tuo terminale.

4. **Avvia l'Intelligenza Artificiale (Protocollo SINTESI):**
  Una volta che l'ambiente è attivo, lancia lo script per far giocare l'agente:

  Bash
  ```
  python main.py
  ```
