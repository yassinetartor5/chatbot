# 1. Utiliser l'image Python complète
FROM python:3.10

# 2. Définir le répertoire de travail
WORKDIR /app

# 3. Préparer le terrain
RUN pip install --upgrade pip setuptools wheel

# 4. Installer les dépendances "faciles"
RUN pip install --no-cache-dir \
    Flask==3.0.0 \
    langchain==0.2.14 \
    langchain-community==0.2.12 \
    langchain-core==0.2.37 \
    langchain-ollama==0.1.1 \
    langchain-text-splitters==0.2.2

# 5. LA SOLUTION : Utiliser une version ultra-stable de ChromaDB
RUN pip install --no-cache-dir chromadb==0.4.24 langchain-chroma==0.1.3

# 6. Copier le projet
COPY . .

# 7. Exposer le port
EXPOSE 5000

# 8. Lancement
CMD ["python", "ppp_serveur.py"]