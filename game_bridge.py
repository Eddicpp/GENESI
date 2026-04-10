import os
import time

# Zittiamo i messaggi di errore SAM/Gaze prima di importare altro
os.environ["CORE_MODEL_SAM_ENABLED"] = "False"
os.environ["CORE_MODEL_SAM2_ENABLED"] = "False"
os.environ["CORE_MODEL_GAZE_ENABLED"] = "False"
os.environ["CORE_MODEL_YOLO_WORLD_ENABLED"] = "False"

import cv2
import numpy as np
import pydirectinput
from mss import mss
from inference import get_model 

# --- CONFIGURAZIONE ---
API_KEY = "RFDAUZBFnAaoGSGitTMv"
MODEL_ID = "hollow-knight/3" 
SOGLIA = 0.50
CARTELLA_SAVE = "frame_locali"

if not os.path.exists(CARTELLA_SAVE):
    os.makedirs(CARTELLA_SAVE)

# --- CARICAMENTO MODELLO ---
print("⏳ Caricamento del modello 'hollow-knight/3' in corso...")
try:
    model = get_model(model_id=MODEL_ID, api_key=API_KEY)
    print("✅ Modello caricato correttamente in locale!")
except Exception as e:
    print(f"❌ Errore fatale: {e}")
    exit()

monitor = {"top": 0, "left": 0, "width": 1280, "height": 720}
contatore = 0

with mss() as sct:
    print("🎮 AI IN FUNZIONE. Premi 'q' per uscire.")
    
    while True:
        t_inizio = time.time()

        # 1. Cattura
        screenshot = sct.grab(monitor)
        frame = np.array(screenshot)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        # 2. Inferenza locale (molto rapida)
        results = model.infer(frame)[0]
        predizioni = results.predictions

        # 3. Analisi e Disegno
        for p in predizioni:
            if p.confidence > SOGLIA:
                x, y, w, h = int(p.x), int(p.y), int(p.width), int(p.height)
                x1, y1 = x - w//2, y - h//2
                x2, y2 = x + w//2, y + h//2

                # Disegniamo i rettangoli
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{p.class_name} {p.confidence:.2f}", (x1, y1-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # Se vede un nemico ed è abbastanza sicuro, attacca
                if p.class_name == 'enemy' and p.confidence > 0.6:
                    pydirectinput.press('x')

        # 4. Calcolo FPS
        # $FPS = \frac{1}{\text{tempo di ciclo}}$
        fps = 1 / (time.time() - t_inizio)
        cv2.putText(frame, f"FPS LOCALI: {fps:.2f}", (10, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # 5. Visualizzazione e salvataggio (1 ogni 5 frame per non intasare il disco)
        cv2.imshow("HK Local AI", frame)
        if contatore % 5 == 0:
            cv2.imwrite(f"{CARTELLA_SAVE}/frame_{contatore}.jpg", frame)
        contatore += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cv2.destroyAllWindows()