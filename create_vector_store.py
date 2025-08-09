import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

# 1. Load the data from our small CSV file
print("Loading recipe data...")
try:
    df = pd.read_csv('recipes.csv')
except FileNotFoundError:
    print("Error: recipes.csv not found. Please make sure the file is in the project folder.")
    exit()

# Combine the most important parts of the recipe into one text string
df['combined_text'] = df['title'].fillna('') + ' | Ingredients: ' + df['ingredients'].fillna('') + ' | Directions: ' + df['directions'].fillna('')

# 2. Create the embeddings (the numerical representation for each recipe)
print("Creating embeddings...")
# 'all-MiniLM-L6-v2' is an efficient model for creating these vectors
model = SentenceTransformer('all-MiniLM-L6-v2') 
embeddings = model.encode(df['combined_text'].tolist(), show_progress_bar=True)

# 3. Build the FAISS index for fast searching
print("Building FAISS index...")
vector_dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(vector_dimension)
index.add(np.array(embeddings).astype('float32'))

# 4. Save the index and the recipe text data for later use
print("Saving index and data...")
faiss.write_index(index, 'recipe_index.faiss')
with open('recipe_data.pkl', 'wb') as f:
    pickle.dump(df['combined_text'].tolist(), f)

print("\nSetup complete! Your recipe 'map' (vector store) is ready.")