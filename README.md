# Federated Learning – kísérletek (Fashion-MNIST)

## Röviden
A projekt federated learning (FL) kísérleteket tartalmaz Fashion-MNIST adathalmazon.
A cél annak bemutatása, hogy az **IID vs non-IID** adateloszlás, az aggregációs módszer (FedAvg / FedProx),
a **differenciális adatvédelem (DP)** és egy egyszerű **adatmérgezési támadás (label flipping)**
hogyan hat a modell teljesítményére.

## Tartalom / fájlok
- `Fedlearning.ipynb` – összefoglaló notebook (fő belépési pont)
- `01_iid_vs_noniid_explained.ipynb` – IID vs non-IID magyarázat + szemléltetés
- `02_central_baseline.ipynb` – központosított (centralized) baseline tanítás
- `03_Checking_the_data_structure.ipynb` – adatszerkezet / betöltés ellenőrzése
- `04_One_client_IDD.ipynb` – 1 klienses (IID) kísérlet
- `05_One_client_NONIDD.ipynb` – 1 klienses (non-IID) kísérlet
- `fl_sim.py` – FL szimuláció (pl. FedAvg, Dirichlet split)
- `env_sanity_check.py` – környezet/függőségek gyors ellenőrzése
- `Federated_Learning_rovid_dokumentacio.docx` – rövid összefoglaló dokumentáció
- `requirements.txt` – függőségek

## Használt adathalmaz és modell
- **Dataset:** Fashion-MNIST (28x28 szürkeárnyalatos képek, 10 osztály)
- **Modell:** egyszerű CNN (kisméretű, hogy az FL hatások jól látszódjanak)

## Reprodukálás (telepítés)
### 1) Virtuális környezet
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows
python -m pip install --upgrade pip # frissítés
python -m pip install -r requirements.txt # függőségek telepítése
```