import os
import threading
import time

class DamageListener:
    def __init__(self):
        # Percorso standard di Hollow Knight su Windows
        self.log_path = os.path.expandvars(r'%USERPROFILE%\AppData\LocalLow\Team Cherry\Hollow Knight\Player.log')
        self.last_damage = None
        self.lock = threading.Lock()
        self.running = True
        
        print(f"[*] Inizializzazione Listener...")
        print(f"[*] Percorso log: {self.log_path}")

        # Controlla se il file esiste, altrimenti avvisa l'utente
        if not os.path.exists(self.log_path):
            print("[!] ATTENZIONE: Il file Player.log non esiste. Avvia Hollow Knight!")
        else:
            print("[+] File Player.log trovato.")

        self.thread = threading.Thread(target=self.follow_log, daemon=True)
        self.thread.start()

    def follow_log(self):
        # Attendi che il file venga creato se non esiste all'avvio
        while self.running and not os.path.exists(self.log_path):
            time.sleep(1)

        with open(self.log_path, "r", encoding="utf-8", errors="ignore") as f:
            # Vai alla fine del file per non leggere i vecchi colpi delle sessioni precedenti
            f.seek(0, os.SEEK_END)
            print("[*] In ascolto di nuovi dati (DATA_COLLECTOR)...")
            
            while self.running:
                line = f.readline()
                if not line:
                    time.sleep(0.01) # Non saturare la CPU
                    continue
                
                if "DATA_COLLECTOR|" in line:
                    try:
                        # Estrazione: DATA_COLLECTOR|Attaccante|Danno|HP
                        parts = line.split("DATA_COLLECTOR|")[1].strip().split("|")
                        if len(parts) >= 3:
                            event = {
                                'attacker': parts[0],
                                'damage': parts[1],
                                'hp': parts[2]
                            }
                            with self.lock:
                                self.last_damage = event
                    except Exception as e:
                        print(f"[!] Errore parsing riga: {e}")

    def get_last_damage(self):
        with self.lock:
            damage = self.last_damage
            self.last_damage = None 
        return damage

def run_test():
    listener = DamageListener()
    print("\n" + "="*50)
    print("TEST AVVIATO: Fatti colpire da un nemico nel gioco!")
    print("Premi CTRL+C per terminare il test.")
    print("="*50 + "\n")

    try:
        while True:
            # Simula il controllo che farebbe il tuo RewardCalculator
            damage = listener.get_last_damage()
            
            if damage:
                print(f"🔔 COLPO RILEVATO!")
                print(f"   Nemico: {damage['attacker']}")
                print(f"   Danno:  {damage['damage']}")
                print(f"   HP:     {damage['hp']}")
                print("-" * 30)
            
            time.sleep(0.1) # Controlla ogni 100ms
    except KeyboardInterrupt:
        print("\n[*] Test terminato dall'utente.")
        listener.running = False

if __name__ == "__main__":
    run_test()