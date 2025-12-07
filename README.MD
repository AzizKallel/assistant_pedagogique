Assistant Pédagogique – NLP (Projet 2)

Ce projet implémente un assistant pédagogique capable de :

 Résumer un document PDF

 Répondre aux questions via RAG

 Générer des quiz QCM

Interface Streamlit

1️⃣ Prérequis

Python 3.9+

Git

RAM conseillée : 8GB

2️⃣ Installation
git clone https://github.com/AzizKallel/assistant_pedagogique.git
cd assistant_pedagogique
python -m venv .venv
.venv\Scripts\Activate.ps1     
pip install -r requirements_fixed.txt

3️⃣ Lancement de l'application
streamlit run app_streamlit.py


Interface → http://localhost:8501

4️⃣ Utilisation

Importer un PDF

Indexer

Résumer

Générer quiz

Poser questions

5️⃣ Architecture
PDF -> Chunk -> Embeddings -> FAISS DB -> RAG
                   |
                   └--> Résumé + Quiz

